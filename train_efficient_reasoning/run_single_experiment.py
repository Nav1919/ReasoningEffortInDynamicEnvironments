"""Run one frozen-prompt Freeway trajectory, with separate actor/advisor models.

CLI: python -m train_efficient_reasoning.run_single_experiment --seed 1
     --time-pressure 256 --log-path NEW.json
Import run_experiment(...). It returns a dictionary with y_max, t, and
collisions, plus the saved episode. Callers score those values themselves.
Inputs: model tags, seed selector and words revealed per action. Output: atomic,
checkpointed JSON compatible with decision_model_experiments.replay. No window
or wall-clock environment ticking. Tests: tests/test_baselines.py in this package.
See README.md for the fixed budget, recorded outcome, and prompt provenance.
"""

import argparse
import copy
import gzip
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from decision_model_experiments.experiment_runner import (
    _make_freeway, convert_scalar, revealed_reasoning_prefixes,
)
from decision_model_experiments.models import DEFAULT_HOST, post_json
from train_efficient_reasoning.actor import (
    Actor, DEFAULT_MODEL, MODEL_SEED, NUM_CTX, TEMPERATURE, TIMEOUT_SECONDS,
)
from train_efficient_reasoning.advisor import (
    Advisor, HISTORY_LIMIT, MAX_TOKENS, PROMPT_SHA256 as ADVISOR_HASH,
)


def now():
    return datetime.now(timezone.utc).isoformat()


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))}


def write_json(path, data):
    """Replace only our own checkpoint, so readers never see half-written JSON."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=convert_scalar)
        handle.write("\n")
    temporary.replace(path)


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def fetch_metadata(reasoner_model, actor_model):
    """Resolve installed model digests without pulling or modifying any model."""
    with urlopen(DEFAULT_HOST + "/api/tags", timeout=30) as response:
        tags = json.load(response)["models"]
    result = {}
    cache = {}
    for role, model in (("reasoner", reasoner_model), ("actor", actor_model)):
        if model not in cache:
            canonical = model if ":" in model else model + ":latest"
            tag = next((t for t in tags if t["name"] in {model, canonical}), None)
            if tag is None:
                raise ValueError(f"Model is not installed: {model}")
            cache[model] = {"model": model, "digest": tag["digest"],
                            "show": post_json("show", {"model": model})}
        result[role] = cache[model]
    return result


def recent_action_history(steps, limit=HISTORY_LIMIT):
    """Return the last executed actions as action, y before the action, and collision."""
    history = []
    for step in steps[-limit:]:
        history.append(dict(
            action=step["action"],
            y=int(step["observation_before"]["state"]["player_states"]),
            collision=bool(step["collision"]),
        ))
    return history


def settings(seed, time_pressure, reasoner_model, actor_model):
    """One recorded configuration; only model tags, map and reveal size vary."""
    return dict(
        seed=seed, model_seed=MODEL_SEED, model=reasoner_model,
        actor_model=actor_model, time_pressure=time_pressure,
        context_mode="reasoning", experiment="reasoning", guidance=True,
        tokenization_method="whitespace", observation_freshness="live",
        board="structured", thinking="on", actor_thinking=False,
        reasoning_tokens=MAX_TOKENS, actor_tokens=16, num_ctx=NUM_CTX,
        temperature=TEMPERATURE, timeout_seconds=TIMEOUT_SECONDS,
        fallback_action="S",
        prompt_hashes={"advisor": ADVISOR_HASH},
    )


def summarize(episode, error=None, interrupted=False):
    """Record y_max, t, and collisions from saved transitions.

    Terminal observations can be empty; the successful final U still reaches
    y=9. These components are recorded for every saved trajectory, including
    interrupted and failed ones. This function does not score them.
    """
    steps = episode["steps"]
    last = steps[-1] if steps else {}
    ended = bool(last.get("done"))
    success = bool(ended and last["action"] == "U" and
                   int(last["observation_before"]["state"]["player_states"]) == 8)
    observations = [episode.get("initial_observation") or {}]
    observations += [s[key] for s in steps for key in ("observation_before", "observation_after")]
    heights = [int(o["state"]["player_states"]) for o in observations if o.get("state")]
    y_max = max(heights + ([9] if success else [0]))
    collisions = sum(int(s["collision"]) for s in steps)
    t = int(last.get("turn", 0))
    complete = ended and error is None
    calls = [c["generation"] for c in episode["observer_cycles"]]
    calls += [s["actor_result"] for s in steps]
    calls += episode.get("failed_calls", [])
    return dict(
        status="interrupted" if interrupted else "failed" if error else "completed" if complete else "running",
        episode_ended=ended, success=success, t=t, turns=t, y_max=y_max,
        collisions=collisions,
        final_score=last.get("score", episode.get("initial_game_score")),
        observer_call_count=len(episode["observer_cycles"]),
        fallback_count=sum(s["source"] == "fallback" for s in steps),
        input_tokens=sum(c.get("input_tokens") or 0 for c in calls),
        output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
        request_latency_seconds=sum(c.get("latency_seconds") or 0 for c in calls),
        error=error,
    )


def outcome(episode):
    """Return the recorded components callers use for their own calculations."""
    summary = episode["summary"]
    t = summary["t"] if "t" in summary else summary.get("turns")
    return {"y_max": summary.get("y_max"), "t": t, "collisions": summary.get("collisions")}


def run_experiment(*, seed, time_pressure, log_path, reasoner_model=DEFAULT_MODEL,
                   actor_model=DEFAULT_MODEL, actor=None, advisor=None,
                   metadata=None, env_factory=_make_freeway, expected=None):
    """Run one episode and return y_max, t, collisions, status, and the log.

    Injectable agents, metadata, and environment enable offline tests. The
    returned dictionary does not include a reward; callers combine the
    components. `episode` is the canonical saved JSON.
    """
    if seed not in range(8) or time_pressure <= 0:
        raise ValueError("seed must be 0..7 and time_pressure must be positive")
    path = Path(log_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the file exclusively; resuming a suite never overwrites an episode.
    with path.open("x"):
        pass
    episode = dict(environment="Freeway-v0", requested_seed=seed, real_seed=None,
                   settings=settings(seed, time_pressure, reasoner_model, actor_model),
                   started_at=now(), initial_observation=None, initial_game_score=None,
                   model_metadata=None, actor_model_metadata=None, warmup={},
                   observer_cycles=[], steps=[], failed_calls=[], summary=None)
    error = None
    interrupted = False
    phase = None

    def checkpoint():
        episode["summary"] = summarize(episode, error, interrupted)
        write_json(path, episode)

    try:
        checkpoint()
        metadata = metadata or fetch_metadata(reasoner_model, actor_model)
        if expected:
            if expected["implementation_sha256"] != source_hashes():
                raise ValueError("Frozen implementation changed")
            for key, value in expected["config"].items():
                if episode["settings"].get(key) != value:
                    raise ValueError(f"Frozen configuration changed: {key}")
            if {k: v["digest"] for k, v in metadata.items()} != expected["model_digests"]:
                raise ValueError("Frozen model digest changed")
        episode["model_metadata"] = metadata["reasoner"]["show"]
        episode["actor_model_metadata"] = metadata["actor"]["show"]
        episode["settings"]["model_digests"] = {role: m["digest"] for role, m in metadata.items()}
        advisor = advisor or Advisor(reasoner_model)
        actor = actor or Actor(actor_model)
        env, real_seed, _ = env_factory(seed)
        observation, done = env.reset()
        episode["real_seed"] = int(real_seed)
        episode["initial_observation"] = copy.deepcopy(observation)
        episode["initial_game_score"] = float(env.reward)
        # Warm each distinct model once. Warmups are kept out of decision usage.
        for agent in (advisor, actor):
            if agent.model not in episode["warmup"]:
                result = agent.client.call_reasoning_model("Return only S.", max_tokens=8, think=False)
                episode["warmup"][agent.model] = asdict(result)
                if result.error:
                    raise RuntimeError(result.error)
        checkpoint()
        while not done:
            phase = "advisor"
            episode["pending_request"] = {"role": phase, "observation": copy.deepcopy(observation)}
            checkpoint()
            trace = advisor.think(
                observation, recent_action_history(episode["steps"], HISTORY_LIMIT),
            )
            generation = asdict(advisor.last_result)
            prefixes = revealed_reasoning_prefixes(trace, time_pressure)
            cycle_id = len(episode["observer_cycles"])
            episode["observer_cycles"].append(dict(
                id=cycle_id, observation=copy.deepcopy(observation), reasoning=trace,
                token_count=len(trace.split()), tokenization_method="whitespace",
                generation=generation, input_tokens=generation["input_tokens"],
                output_tokens=generation["output_tokens"], error=generation["error"],
                latency_seconds=generation["latency_seconds"],
                prefix_lengths=[len(p.split()) for p in prefixes],
            ))
            episode.pop("pending_request", None)
            checkpoint()
            if generation["error"] or not prefixes:
                raise RuntimeError(generation["error"] or "Advisor returned an empty trace")
            for prefix in prefixes:
                phase = "actor"
                episode["pending_request"] = {"role": phase, "revealed_reasoning": prefix}
                checkpoint()
                action = actor.act(observation, prefix)
                result = asdict(actor.last_result)
                if result["error"] or result["thinking"]:
                    episode["failed_calls"].append(result)
                    raise RuntimeError(result["error"] or "Actor returned hidden reasoning despite think=False")
                before = copy.deepcopy(observation)
                observation, done, score, collision = env.step(action)
                episode["steps"].append(dict(
                    turn=int(env.game_turn), observation_before=before,
                    observation_after=copy.deepcopy(observation), action=action,
                    source=actor.last_action_source, score=float(score),
                    collision=bool(collision), done=bool(done),
                    context_mode="reasoning", context=actor.last_context,
                    observer_cycle_id=cycle_id, revealed_token_count=len(prefix.split()),
                    actor_result=result, actor_attempts=[],
                ))
                episode.pop("pending_request", None)
                checkpoint()
                print(f"seed={seed} tp={time_pressure} turn={env.game_turn} action={action} collision={bool(collision)}", flush=True)
                if done:
                    break
    except KeyboardInterrupt:
        error, interrupted = "KeyboardInterrupt: interrupted", True
        raise
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    finally:
        # Preserve the actual in-flight prompt when a request is interrupted;
        # response/tokens remain missing rather than being fabricated.
        if episode.get("pending_request"):
            agent = advisor if phase == "advisor" else actor
            episode["pending_request"]["prompt"] = getattr(agent, "last_prompt", "")
            episode["pending_request"]["error"] = error
        episode["finished_at"] = now()
        checkpoint()
    # Reload so callers see JSON types, not simulator tuples or NumPy scalars.
    saved = read_json(path)
    return {**outcome(saved), "status": saved["summary"]["status"], "episode": saved}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(8), required=True)
    parser.add_argument("--time-pressure", type=int, required=True)
    parser.add_argument("--reasoner-model", default=DEFAULT_MODEL)
    parser.add_argument("--actor-model", default=DEFAULT_MODEL)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Validate the batch's frozen configuration")
    args = parser.parse_args(argv)
    options = vars(args)
    manifest = options.pop("manifest")
    result = run_experiment(**options, expected=read_json(manifest) if manifest else None)
    print(json.dumps(result["episode"]["summary"], indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

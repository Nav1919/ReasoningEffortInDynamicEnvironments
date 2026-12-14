# Run four matched CPU Freeway baselines with a measured pilot, a shared logical clock, and a
# wall-clock deadline.
# Use python -m age_study.cpu_baselines --help. Requires local Ollama for model calls and pinned
# Freeway for replay. Writes a manifest and raw JSONL checkpoints.
# Tests: age_study/tests/test_cpu_baselines.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68).
# Added regression coverage: age_study/tests/test_cpu_evidence_regressions.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/73).
# Remaining coverage: Live Ollama and pilot escalation/resume still need a dedicated check.

"""CPU-only matched Freeway baselines using the observation-age study clock."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import platform
import time
from urllib.request import urlopen

from age_study.common import (
    HORIZON_AFTER_ACTION, SPLITS, delay_turns, greedy_safe_action, make_env, plain,
    player_y, step_outcome,
)
from decision_model_experiments.actor_agent import build_actor_prompt
from decision_model_experiments.experiment_runner import build_actor_context
from decision_model_experiments.models import ModelClient, ModelConfig, parse_action, post_json

MODEL = "qwen3:4b-q4_K_M"
STRATEGIES = ("always_up", "greedy", "quick", "deliberate")
RATE = 1000
QUICK_CAP = 16
SEED = 7
LIMIT = 1500


def append(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def api(name, timeout=5):
    with urlopen(f"http://127.0.0.1:11434/api/{name}", timeout=timeout) as response:
        return json.load(response)


def prompt_for(env, variant):
    observation = plain(env.observe())
    context = build_actor_context("reasoning", "", observation)
    if variant == "concise":
        return (
            f"Freeway. You are at y={player_y(env)} and the goal is y=9. "
            "U moves up one lane, D down one lane, S stays. A collision resets you "
            "to y=0. Look only one turn ahead. Prefer safe U, then safe S, then D. "
            "You move first. Cars move and may wrap before collision is checked. "
            "The player is at x=0. Each car is [lane, front_x, direction, speed, length]. "
            "The body extends behind the front, opposite its direction. "
            "If using internal reasoning, keep it to two short sentences. "
            "Return exactly one letter: U, D, or S.\n\n"
            + context
        )
    return (build_actor_prompt(context, player_y(env))
            + "\n\nReply with exactly one letter: U, D, or S.")


def model_call(env, strategy, cap, deadline, digest, variant="actor"):
    def cpu_post(endpoint, payload):
        payload["options"]["num_gpu"] = 0
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("execution deadline")
        request_limit = 120 if variant == "concise" else 90
        return post_json(endpoint, payload, timeout_seconds=min(request_limit, remaining))

    client = ModelClient(ModelConfig(reasoning_model=MODEL, seed=SEED, temperature=0),
                         post_json_fn=cpu_post)
    result = client.call_reasoning_model(prompt_for(env, variant), cap,
                                         think=strategy == "deliberate")
    response = result.response or {}
    action = parse_action(result.response, result.error)
    loaded = None
    if not result.error and time.monotonic() < deadline:
        loaded = next((row for row in api("ps", timeout=max(.05, min(5, deadline - time.monotonic())))["models"] if row["name"] == MODEL), {})
        if loaded.get("size_vram") != 0 or loaded.get("digest") != digest:
            raise RuntimeError(f"CPU/model identity check failed: {loaded}")
        if result.output_tokens is None or result.output_tokens > cap:
            raise RuntimeError("Ollama generation count missing or exceeded the cap")
    error = result.error or ""
    return {
        "action": action, "tokens": result.output_tokens, "latency_s": result.latency_seconds,
        "prompt_s": response.get("prompt_eval_duration", 0) / 1e9 if response else None,
        "generation_s": response.get("eval_duration", 0) / 1e9 if response else None,
        "load_s": response.get("load_duration", 0) / 1e9 if response else None,
        "invalid": bool(response and action is None and result.done_reason != "length"),
        "truncated": result.done_reason == "length",
        "timed_out": "timed out" in error.lower() or "timeouterror" in error.lower(),
        "error": result.error, "request": result.payload, "response": result.response,
        "prompt_variant": variant, "loaded_model": loaded,
    }


def pilot(output, deadline, digest):
    states = [(difficulty, make_env(difficulty, 0)[0]) for difficulty in ("E", "H")]
    previous = read_rows(output / "pilot.jsonl") if (output / "pilot.jsonl").exists() else []
    for variant, cap in (("actor", 128), ("actor", 384), ("actor", 768),
                         ("concise", 256), ("concise", 384), ("concise", 768)):
        current = []
        for difficulty, env in states:
            first = cap == (128 if variant == "actor" else 256)
            modes = ("quick", "deliberate") if first else ("deliberate",)
            for mode in modes:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Pilot exceeded the 25-minute execution deadline")
                budget = QUICK_CAP if mode == "quick" else cap
                row = next((r for r in previous if r.get("prompt_variant", "actor") == variant
                            and r["difficulty"] == difficulty and r["strategy"] == mode
                            and r["request"]["options"]["num_predict"] == budget), None)
                if row is None:
                    row = model_call(env, mode, budget, deadline, digest, variant)
                    row.update(strategy=mode, difficulty=difficulty, seed=0)
                    append(output / "pilot.jsonl", row)
                    print(difficulty, mode, variant, budget, {k: row[k] for k in (
                        "action", "tokens", "latency_s", "prompt_s", "truncated", "error"
                    )}, flush=True)
                current.append(row)
        deliberate = [row for row in current if row["strategy"] == "deliberate"]
        if all(row["action"] for row in deliberate):
            return variant, cap

    # If no budget works on both development states, use the variant/budget
    # with more valid pilot actions, breaking ties by the smaller cap.
    groups = {}
    for row in read_rows(output / "pilot.jsonl"):
        if row["strategy"] == "deliberate":
            key = row.get("prompt_variant", "actor"), row["request"]["options"]["num_predict"]
            groups.setdefault(key, []).append(row)
    eligible = {key: rows for key, rows in groups.items()
                if len(rows) == 2 and all(not row["error"] for row in rows)}
    if not eligible:
        raise RuntimeError("No deliberate pilot setting measured two responses")
    return max(eligible, key=lambda key: (sum(bool(r["action"]) for r in eligible[key]), -key[1]))


def pilot_estimates(rows, variant, cap):
    estimates = {}
    for mode, budget in (("quick", QUICK_CAP), ("deliberate", cap)):
        calls = [r for r in rows if r["strategy"] == mode
                 and r.get("prompt_variant", "actor") == variant
                 and r["request"]["options"]["num_predict"] == budget and not r["error"]]
        if not calls:
            raise RuntimeError(f"No pilot measurements for {mode}")
        successes = [r for r in calls if r["action"]]
        total_tokens = sum(r["tokens"] for r in calls)
        generation_s = sum(r["generation_s"] for r in calls)
        estimates[mode] = {
            "calls": len(calls), "valid": len(successes),
            "truncated": sum(r["truncated"] for r in calls),
            "generated_tokens_per_s": total_tokens / generation_s,
            "mean_prompt_s": sum(r["prompt_s"] for r in calls) / len(calls),
            "mean_latency_s": sum(r["latency_s"] for r in calls) / len(calls),
            "estimated_max_budget_call_s": max(
                r["latency_s"] - r["load_s"] - r["generation_s"] for r in calls
            ) + budget * max(r["generation_s"] / r["tokens"] for r in calls),
        }
    return estimates


def select_protocol(output, deadline, variant, cap):
    estimates = pilot_estimates(read_rows(output / "pilot.jsonl"), variant, cap)
    pair_s = sum(m["estimated_max_budget_call_s"] for m in estimates.values())
    remaining = max(0, deadline - time.monotonic())
    # Leave 20% headroom for later boards and episode/checkpoint overhead.
    pair_budget = int(remaining / (1.2 * pair_s))
    progress_checks = [("gameplay", n, horizon) for n, horizon in
                       ((4, 30), (4, 20), (2, 20))]
    protocol, pairs, horizon = next(
        ((kind, boards, h) for kind, boards, h in progress_checks if boards * h <= pair_budget),
        ("decision_replay", min(20, pair_budget // 4 * 4), 1 + HORIZON_AFTER_ACTION),
    )
    boards = []
    if protocol == "gameplay":
        for seed in SPLITS["test"][:pairs // 2]:
            for difficulty in ("E", "H"):
                boards.append(dict(id=f"{difficulty}-s{seed}", difficulty=difficulty,
                                   seed=seed, prefix=""))
    else:
        snapshots = read_rows(Path(__file__).with_name("data") / "snapshots.jsonl")
        groups = []
        for seed in SPLITS["test"][:2]:
            for difficulty in ("E", "H"):
                group = [s for s in snapshots if s["split"] == "test"
                         and s["seed"] == seed and s["difficulty"] == difficulty]
                groups.append(sorted(group, key=lambda s: sha256(s["id"].encode()).digest()))
        for index in range(pairs // 4):
            for group in groups:
                snap = group[index]
                env, actual = make_env(snap["difficulty"], snap["seed"], snap["prefix"])
                if plain(env.observe()) != snap["observation"] or actual != snap["actual_seed"]:
                    raise RuntimeError(f"Snapshot replay mismatch: {snap['id']}")
                boards.append({k: snap[k] for k in ("id", "difficulty", "seed", "prefix")})
    for board in boards:
        _, board["actual_seed"] = make_env(board["difficulty"], board["seed"], board["prefix"])
    config = {
        "protocol": protocol, "boards": boards, "horizon": horizon, "model": MODEL,
        "strategies": STRATEGIES, "tokens_per_turn": RATE, "quick_cap": QUICK_CAP,
        "deliberate_cap": cap, "prompt_variant": variant, "sampling_seed": SEED,
        "temperature": 0, "num_ctx": 4096,
        "num_gpu": 0, "fallback": "S", "waiting": "S", "replay_continuation": "greedy",
        "pilot": estimates, "remaining_s_at_freeze": remaining,
        "estimated_four_board_30_turn_s": 120 * pair_s,
        "estimated_final_s": len(boards) * pair_s * (horizon if protocol == "gameplay" else 1),
        "pairs_affordable_with_headroom": pair_budget,
    }
    write(output / "config.json", config)
    return config


def episode(board, strategy, config, output, deadline, digest):
    env, actual = make_env(board["difficulty"], board["seed"], board["prefix"])
    if actual != board["actual_seed"]:
        raise RuntimeError("Board seed mismatch")
    horizon = config["horizon"]
    y0 = player_y(env)
    crossing = False
    peak = y0
    turns = []
    calls = []
    interrupted = False
    job = dict(board_id=board["id"], strategy=strategy)
    while len(turns) < horizon and not env.terminal:
        if time.monotonic() >= deadline:
            interrupted = True
            break
        if config["protocol"] == "decision_replay" and turns:
            action, delay, fallback = greedy_safe_action(env), 0, None
        elif strategy in ("always_up", "greedy"):
            action = "U" if strategy == "always_up" else greedy_safe_action(env)
            delay, fallback = 0, None
        else:
            cap = config["quick_cap"] if strategy == "quick" else config["deliberate_cap"]
            call = model_call(env, strategy, cap, deadline, digest, config["prompt_variant"])
            calls.append(call)
            append(output / "decisions.jsonl", dict(job, observation_turn=len(turns), **call))
            if time.monotonic() >= deadline:
                interrupted = True
                break
            action = call["action"] or "S"
            fallback = "S" if call["action"] is None else None
            delay = delay_turns(call["tokens"] or 0, RATE)

        for step in ["S"] * delay + [action]:
            env, collision, crossed, _ = step_outcome(env, step)
            y = 9 if crossed else player_y(env)
            crossing |= crossed
            peak = max(peak, y)
            turns.append(dict(action=step, collision=collision, crossing=crossed, y=y))
            if env.terminal or len(turns) == horizon:
                break
        if fallback:
            calls[-1]["fallback_action"] = fallback
    final_y = 9 if crossing else player_y(env)
    token_counts = [c["tokens"] for c in calls if c["tokens"] is not None]
    seconds = sum(c["latency_s"] for c in calls)
    return dict(board, **job, completed=not interrupted, crossing=crossing,
                model=config["model"] if strategy in ("quick", "deliberate") else None,
                environment_turns=len(turns), model_calls=len(calls), start_y=y0,
                final_y=final_y, progress=final_y - y0, max_progress=peak - y0,
                collisions=sum(t["collision"] for t in turns),
                generated_tokens=sum(token_counts), calls_with_tokens=len(token_counts),
                mean_tokens_per_decision=(sum(token_counts) / len(token_counts)
                                          if token_counts else None),
                inference_s=seconds,
                mean_latency_per_decision=seconds / len(calls) if calls else None,
                invalid_responses=sum(c["invalid"] for c in calls),
                truncated_responses=sum(c["truncated"] for c in calls),
                timed_out_responses=sum(c["timed_out"] for c in calls),
                errors=sum(bool(c["error"]) for c in calls),
                fallback_actions=[c["fallback_action"] for c in calls if "fallback_action" in c],
                turns=turns)


def evaluate(output, runtime, config):
    deadline = runtime["deadline_monotonic"]
    print(f"Frozen protocol: {config['protocol']}, {len(config['boards'])} boards, "
          f"{config['horizon']} turns, estimated {config['estimated_final_s']:.0f}s", flush=True)
    if not config["boards"]:
        raise RuntimeError("CPU pilot left insufficient time for a balanced decision evaluation")
    for board in config["boards"]:
        for strategy in STRATEGIES:
            if time.monotonic() >= deadline:
                return
            row = episode(board, strategy, config, output, deadline, runtime["model"]["digest"])
            append(output / "episodes.jsonl", row)
            print(board["id"], strategy, row["progress"], row["completed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-pilot", action="store_true",
                        help="Reuse pilot checkpoints and their original deadline")
    mode.add_argument("--replay-config", type=Path,
                      help="Repeat the exact frozen manifest from an existing output directory")
    args = parser.parse_args()
    if args.resume_pilot:
        if (args.output / "config.json").exists():
            parser.error("configuration already frozen")
        runtime = json.loads((args.output / "runtime.json").read_text())
    else:
        args.output.mkdir(parents=True)
        started = time.monotonic()
        models = api("tags")["models"]
        model = next(row for row in models if row["name"] == MODEL)
        runtime = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "started_monotonic": started, "deadline_monotonic": started + LIMIT,
            "platform": platform.platform(), "python": platform.python_version(),
            "ollama": api("version"), "model": model, "deadline_s": LIMIT, "paid_api_usd": 0,
        }
        write(args.output / "runtime.json", runtime)
    simulator, _ = make_env("E", 0)
    simulator_source = Path(inspect.getfile(type(simulator)))
    runtime["simulator_source_sha256"] = sha256(simulator_source.read_bytes()).hexdigest()
    runtime["packages"] = {package: version(package) for package in ("numpy", "pygame", "realtime-gym")}
    runtime["logical_cpus"] = os.cpu_count()
    try:
        if args.replay_config:
            source = args.replay_config
            config = json.loads((source / "config.json").read_text())
            previous = json.loads((source / "runtime.json").read_text())
            if runtime["model"]["digest"] != previous["model"]["digest"]:
                parser.error("Installed model does not match the recorded digest")
            if runtime["simulator_source_sha256"] != previous["simulator_source_sha256"]:
                parser.error("Installed Freeway simulator does not match the recorded source")
            if (config["model"], config["tokens_per_turn"], config["sampling_seed"]) != (
                MODEL, RATE, SEED
            ):
                parser.error("Config does not match the fixed runner settings")
            write(args.output / "config.json", config)
        else:
            variant, cap = pilot(args.output, runtime["deadline_monotonic"],
                                 runtime["model"]["digest"])
            print(f"Selected deliberate cap: {cap} ({variant})", flush=True)
            config = select_protocol(args.output, runtime["deadline_monotonic"], variant, cap)
        evaluate(args.output, runtime, config)
    finally:
        runtime["finished_utc"] = datetime.now(timezone.utc).isoformat()
        runtime["elapsed_s"] = time.monotonic() - runtime["started_monotonic"]
        write(args.output / "runtime.json", runtime)


if __name__ == "__main__":
    main()

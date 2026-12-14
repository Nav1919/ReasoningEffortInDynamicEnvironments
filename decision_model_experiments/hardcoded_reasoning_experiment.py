# Compare shortened saved reasoning at several token pressures against one reference
#   trajectory.
# Run python -m decision_model_experiments.hardcoded_reasoning_experiment --help. Input summaries must match their stated whitespace budgets. JSON, CSV, and SVG record each pressure separately.
# Tests: tests/test_hardcoded_reasoning_experiment.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/60

"""Replay one successful episode with shortened reasoning pasted into context.

Hypothesis: a summary of the seed-0 reasoning trace, shown in full because
its whitespace length equals the time pressure, is enough for qwen3:8b with
thinking off to repeat that episode's actions. Longer summaries are tried
first. A pressure stops at the first letter that is not the reference
action, because later summaries were written for the reference trajectory.
The other pressures still start from the same seed.

The actor context is the observer context: the summary is labeled
"Revealed reasoning:" and the live Freeway observation follows it. The
actor is the same qwen3:8b agent used by --observer --qwen-actor, with
thinking off and a one-letter budget.

    python -m decision_model_experiments.hardcoded_reasoning_experiment \\
        --output-dir logs/hardcoded_reasoning_time_pressure

That command calls Ollama. Tests stub the actor and do not.
"""

import argparse
import csv
import json
from html import escape
from pathlib import Path

from decision_model_experiments.experiment_runner import (
    REVEALED_REASONING_LABEL,
    _current_player_y,
    _make_freeway,
    build_actor_context,
    convert_scalar,
    count_reasoning_tokens,
    generation_result_fields,
)
from decision_model_experiments.models import ModelClient, ModelConfig
from decision_model_experiments.reasoning_actor_agent import (
    DIRECT_ACTOR_MAX_TOKENS,
    REASONING_ACTOR_NUM_CTX,
    REASONING_ACTOR_TIMEOUT_SECONDS,
    ReasoningActorAgent,
)


DEFAULT_TRACES = (
    Path(__file__).resolve().parent / "hardcoded_reasoning_by_time_pressure.json"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "logs" / "hardcoded_reasoning_time_pressure"
)
# Distinct colors, one per time pressure. High pressure is blue; 8 is orange.
PRESSURE_COLORS = {
    256: "#0072B2",
    128: "#56B4E9",
    64: "#009E73",
    32: "#F0E442",
    16: "#E69F00",
    8: "#D55E00",
}
PRESSURE_DASHES = {
    256: "",
    128: "10 4",
    64: "4 3",
    32: "2 2",
    16: "8 3 2 3",
    8: "1 3",
}


def load_trace_document(path):
    """Load the hardcoded summaries and check that each length matches its pressure."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    pressures = document.get("time_pressures_descending")
    if not pressures or list(pressures) != sorted(pressures, reverse=True):
        raise ValueError("time_pressures_descending must list pressures from high to low")
    by_pressure = document.get("by_time_pressure") or {}
    for pressure in pressures:
        moves = by_pressure.get(str(pressure))
        if not moves:
            raise ValueError(f"time pressure {pressure} has no moves")
        for move in moves:
            tokens = count_reasoning_tokens(move["reasoning"])
            if tokens != pressure:
                raise ValueError(
                    f"turn {move.get('turn')} at time pressure {pressure} "
                    f"has {tokens} whitespace tokens"
                )
            if move.get("expected_action") not in {"U", "D", "S"}:
                raise ValueError(
                    f"turn {move.get('turn')} at time pressure {pressure} "
                    "needs expected_action U, D, or S"
                )
    return document


def build_hardcoded_context(reasoning, observation, board="full"):
    """Show the summary the way --observer --qwen-actor shows a revealed trace."""
    return build_actor_context("observer", reasoning, observation, board=board)


def _player_y_after_step(observation_before, observation_after, action):
    """Row after a step. Freeway's terminal observation is an empty dict."""
    state = observation_after.get("state") if isinstance(observation_after, dict) else None
    if isinstance(state, dict) and "player_states" in state:
        return _current_player_y(observation_after)
    # Reaching y=9 ends the episode before the usual observation is built.
    if action == "U" and _current_player_y(observation_before) == 8:
        return 9
    raise ValueError("step observation has no player row")


def _actor_record(actor):
    return {
        "source": getattr(actor, "last_action_source", None),
        "result": generation_result_fields(getattr(actor, "last_result", None)),
    }


def run_pressure(env, actor, moves, time_pressure, board="full"):
    """Play one pressure from a fresh reset. Stop at the first non-reference letter.

    A matching letter is applied to Freeway. A different letter, a fallback,
    or a failed call is logged and not applied, so later reference summaries
    are not shown against a different trajectory.
    """
    observation, done = env.reset()
    initial_y = _current_player_y(observation)
    steps = []
    stop_reason = None
    for move in moves:
        if done:
            stop_reason = "environment ended before the reference moves were finished"
            break
        context = build_hardcoded_context(
            move["reasoning"], observation, board=board,
        )
        y_before = _current_player_y(observation)
        try:
            action = actor.act(context, current_y=y_before)
            error = None
        except Exception as exception:
            action = None
            error = f"{type(exception).__name__}: {exception}"
        source = getattr(actor, "last_action_source", None)
        expected = move["expected_action"]
        matched = error is None and source == "actor" and action == expected
        record = {
            "turn": move["turn"],
            "player_y_before": y_before,
            "expected_action": expected,
            "action": action,
            "source": source,
            "matched": matched,
            "revealed_reasoning": move["reasoning"],
            "revealed_token_count": time_pressure,
            "revealed_label": REVEALED_REASONING_LABEL,
            "context": context,
            "error": error,
            "actor": _actor_record(actor),
        }
        if not matched:
            if error is not None:
                stop_reason = error
            elif source != "actor":
                stop_reason = f"actor reply was not a letter; source={source}"
            else:
                stop_reason = (
                    f"turn {move['turn']}: actor {action} != reference {expected}"
                )
            steps.append(record)
            print(
                f"time_pressure={time_pressure} turn {move['turn']} | {stop_reason}",
                flush=True,
            )
            break
        print(
            f"time_pressure={time_pressure} turn {move['turn']} {action}",
            flush=True,
        )
        observation_after, done, score, collided = env.step(action)
        record.update({
            "player_y_after": _player_y_after_step(observation, observation_after, action),
            "score": float(score),
            "collision": bool(collided),
            "done": bool(done),
            "observation_before": observation,
            "observation_after": observation_after,
        })
        steps.append(record)
        observation = observation_after
    matched_steps = [step for step in steps if step["matched"]]
    return {
        "time_pressure": time_pressure,
        "initial_player_y": initial_y,
        "steps": steps,
        "matched_turns": len(matched_steps),
        "reference_turns": len(moves),
        "stopped": stop_reason is not None,
        "stop_reason": stop_reason,
        "completed_reference": (
            stop_reason is None and len(matched_steps) == len(moves)
        ),
    }


def player_y_points(result):
    """Starting row, then the row after each action that matched the reference."""
    points = [{
        "turn": 0,
        "player_y": result["initial_player_y"],
        "matched": True,
        "stopped": False,
    }]
    for step in result["steps"]:
        if not step["matched"]:
            points.append({
                "turn": step["turn"],
                "player_y": step["player_y_before"],
                "matched": False,
                "stopped": True,
            })
            break
        points.append({
            "turn": step["turn"],
            "player_y": step["player_y_after"],
            "matched": True,
            "stopped": False,
        })
    return points


def run_experiment(document, make_env, actor_for_pressure, output_dir, board="full"):
    """Run every pressure from high to low and write logs plus the y plot."""
    output_dir = Path(output_dir)
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(
            f"results already exist; choose a new directory: {summary_path}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    seed = int(document.get("source_seed", 0))
    runs = []
    for pressure in document["time_pressures_descending"]:
        moves = document["by_time_pressure"][str(pressure)]
        env = make_env(seed)
        actor = actor_for_pressure(pressure)
        result = run_pressure(env, actor, moves, pressure, board=board)
        result["seed"] = seed
        result["points"] = player_y_points(result)
        _write_json(output_dir / f"pressure_{pressure}.json", result)
        runs.append(result)
        print(
            f"time_pressure={pressure} matched {result['matched_turns']}"
            f"/{result['reference_turns']}"
            + (f" | {result['stop_reason']}" if result["stop_reason"] else " | matched reference"),
            flush=True,
        )
    summary = {
        "source_log": document.get("source_log"),
        "source_seed": seed,
        "source_model": document.get("source_model"),
        "time_pressures_descending": list(document["time_pressures_descending"]),
        "hypothesis": (
            "A full summary whose whitespace length equals the time pressure "
            "lets qwen3:8b with thinking off repeat the reference actions. "
            "Each pressure is a new episode and stops at the first mismatch."
        ),
        "runs": [
            {
                "time_pressure": run["time_pressure"],
                "matched_turns": run["matched_turns"],
                "reference_turns": run["reference_turns"],
                "stopped": run["stopped"],
                "stop_reason": run["stop_reason"],
                "completed_reference": run["completed_reference"],
                "points": run["points"],
                "log": f"pressure_{run['time_pressure']}.json",
            }
            for run in runs
        ],
    }
    _write_json(summary_path, summary)
    figure = render_player_y_svg(runs, seed)
    figure_path = output_dir / "figures" / "player_y_by_time_pressure.svg"
    figure_path.write_text(figure, encoding="utf-8")
    _write_player_y_csv(output_dir / "player_y.csv", runs)
    return summary


def render_player_y_svg(runs, seed):
    """One line per time pressure. A stopped run ends at the mismatched turn."""
    width, height = 980, 480
    left, right, top, bottom = 64, width - 250, 58, height - 58
    points = [point for run in runs for point in run["points"]]
    y_values = [point["player_y"] for point in points]
    y_min = min([0, *y_values]) if y_values else 0
    y_max = max([9, *y_values]) if y_values else 9
    turns = [point["turn"] for point in points] or [0]
    x_min, x_max = 0, max(turns)
    if x_max == x_min:
        x_max += 1

    def sx(turn):
        return left + (turn - x_min) * (right - left) / (x_max - x_min)

    def sy(player_y):
        return bottom - (player_y - y_min) * (bottom - top) / (y_max - y_min)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f"<title>Player y by time pressure, seed {seed}</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(56, 28, f"Player y across turns (seed {seed})", 16, "start", "bold"),
    ]
    for tick in range(int(y_min), int(y_max) + 1):
        y = sy(tick)
        parts.append(_line(left, y, right, y, "#eeeeee", 1, ""))
        parts.append(_text(left - 8, y + 4, tick, 11, "end"))
    for tick in range(x_min, x_max + 1):
        x = sx(tick)
        parts.append(_line(x, top, x, bottom, "#f3f3f3", 1, ""))
        parts.append(_text(x, bottom + 18, tick, 11, "middle"))
    parts.append(_line(left, top, left, bottom, "#333333", 1, ""))
    parts.append(_line(left, bottom, right, bottom, "#333333", 1, ""))
    parts.append(_text((left + right) / 2, height - 16, "turn", 12, "middle"))
    # Draw the longest budget first so a shorter run's stop marker stays visible.
    for run in runs:
        pressure = run["time_pressure"]
        color = PRESSURE_COLORS.get(pressure, "#666666")
        dash = PRESSURE_DASHES.get(pressure, "")
        matched = [point for point in run["points"] if point["matched"]]
        coords = " ".join(
            f"{sx(point['turn']):.1f},{sy(point['player_y']):.1f}" for point in matched
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline data-time-pressure="{pressure}" points="{coords}" fill="none" '
            f'stroke="{color}" stroke-width="2.5"{dash_attr}/>'
        )
        for point in run["points"]:
            marker = "square" if point["stopped"] else "circle"
            radius = 5 if point["stopped"] else 3.5
            parts.append(
                f'<circle data-time-pressure="{pressure}" data-turn="{point["turn"]}" '
                f'data-player-y="{point["player_y"]}" data-stopped="{str(point["stopped"]).lower()}" '
                f'data-marker="{marker}" cx="{sx(point["turn"]):.1f}" cy="{sy(point["player_y"]):.1f}" '
                f'r="{radius}" fill="{color}"/>'
            )
    legend_x = right + 16
    parts.append(_text(legend_x, top + 4, "time pressure", 12, "start", "bold"))
    for index, run in enumerate(runs):
        pressure = run["time_pressure"]
        y = top + 28 + index * 36
        color = PRESSURE_COLORS.get(pressure, "#666666")
        parts.append(
            f'<rect data-time-pressure="{pressure}" x="{legend_x:.1f}" y="{y - 10:.1f}" '
            f'width="14" height="14" fill="{color}"/>'
        )
        label = f"{pressure}"
        if run["stopped"]:
            failed = next(step for step in run["steps"] if not step["matched"])
            label = f"{pressure} stopped at turn {failed['turn']}"
        else:
            label = f"{pressure} matched"
        parts.append(_text(legend_x + 20, y + 2, label, 12, "start"))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _text(x, y, content, size, anchor, weight="normal"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-family="sans-serif" '
        f'text-anchor="{anchor}" font-weight="{weight}" fill="#222222">'
        f"{escape(str(content))}</text>"
    )


def _line(x1, y1, x2, y2, stroke, width, extra):
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}" {extra}/>'
    )


def _write_player_y_csv(path, runs):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            ["time_pressure", "turn", "player_y", "matched", "stopped"],
        )
        writer.writeheader()
        for run in runs:
            for point in run["points"]:
                writer.writerow({
                    "time_pressure": run["time_pressure"],
                    "turn": point["turn"],
                    "player_y": point["player_y"],
                    "matched": point["matched"],
                    "stopped": point["stopped"],
                })


def _write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, default=convert_scalar) + "\n",
        encoding="utf-8",
    )


def _warmup(client):
    result = client.call_reasoning_model("Return only S.", max_tokens=8, think=False)
    if result.error:
        raise RuntimeError(result.error)
    return {
        "error": result.error,
        "latency_seconds": result.latency_seconds,
        "content": result.content,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Show each hardcoded reasoning summary to qwen3:8b and stop a "
            "time pressure when its letter differs from the reference."
        ),
    )
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--pressures",
        type=int,
        nargs="+",
        default=None,
        help="Run only these time pressures, still in high-to-low order.",
    )
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--model-seed", type=int, default=0, dest="model_seed")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    document = load_trace_document(args.traces)
    if args.pressures:
        selected = [p for p in document["time_pressures_descending"] if p in args.pressures]
        missing = sorted(set(args.pressures) - set(selected))
        if missing:
            raise SystemExit(f"unknown time pressure: {missing}")
        document["time_pressures_descending"] = selected
        document["by_time_pressure"] = {
            str(pressure): document["by_time_pressure"][str(pressure)]
            for pressure in selected
        }
    client = ModelClient(ModelConfig(
        reasoning_model=args.model,
        seed=args.model_seed,
        num_ctx=REASONING_ACTOR_NUM_CTX,
        timeout_seconds=REASONING_ACTOR_TIMEOUT_SECONDS,
    ))
    print(f"Loading {args.model}...", flush=True)
    warmup = _warmup(client)
    print(f"Model ready in {warmup['latency_seconds']:.1f}s.", flush=True)
    actor = ReasoningActorAgent(
        client, max_tokens=DIRECT_ACTOR_MAX_TOKENS, thinking=False,
    )

    def make_env(seed):
        # realtimegym.make returns the environment, its mapped seed, and metadata.
        env, real_seed, _ = _make_freeway(seed)
        make_env.real_seed = real_seed
        return env

    summary = run_experiment(
        document,
        make_env,
        lambda pressure: actor,
        args.output_dir,
    )
    summary["real_seed"] = getattr(make_env, "real_seed", None)
    summary["warmup"] = warmup
    summary["model"] = args.model
    summary["actor_num_ctx"] = REASONING_ACTOR_NUM_CTX
    summary["actor_max_tokens"] = DIRECT_ACTOR_MAX_TOKENS
    summary["actor_thinking"] = False
    _write_json(args.output_dir / "summary.json", summary)
    print(f"Results: {args.output_dir}", flush=True)
    return summary


if __name__ == "__main__":
    main()

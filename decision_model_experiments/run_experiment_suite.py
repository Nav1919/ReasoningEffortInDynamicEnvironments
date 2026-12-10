# Run decision-model comparisons across shared seed selectors and summarize comparable
#   episodes.
# Run python -m decision_model_experiments.run_experiment_suite --help. The suite keeps episode JSON logs separate from aggregate tables and figures.
# Tests: tests/test_run_experiment_suite.py uses synthetic logs and subprocess
#   substitutes.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59

"""Run each decision-model agent on shared Freeway seeds and compare them.

One episode is still `experiment_runner`. This module calls that runner once
per agent and environment seed, so each game keeps its existing JSON log.
After the episodes finish, it writes a separate results folder with the
matched comparisons:

1. Player y over time, one series per agent, one figure per environment seed.
2. Final score for each agent, grouped so a score is only beside the same seed.
3. A side-by-side move distribution for each environment seed.

The model sampling seed is shared by every agent. Environment seeds are the
matched starts. The suite records both numbers and does not decide a winner.

Usage from the repository root:

    python -m decision_model_experiments.experiment_runner \\
        --state --seed 0 --no-render --log-path logs/state_seed0.json
    python -m decision_model_experiments.run_experiment_suite \\
        --seeds 0 1 2 --no-render \\
        --results-dir results/decision_model_suite_01

Inputs: the agents (`state`, `advisor`, `observer`, `generic`, `domain`),
the environment seeds, and the same model, budget, thinking, and board
settings as one episode. `reasoning` is the Qwen actor. It stays out of a
suite run unless named with `--experiments`. Outputs: episode logs under `logs/` (or `--log-dir`) and
`manifest.json`, `comparison.json`, CSV tables, and SVG figures in the
results directory. An existing results directory is refused. A failed
episode remains in its log and in the results with its error; the other
seeds still run. A keyboard interrupt saves the episodes that already
finished, then stops the suite.

Tests: `python -m unittest tests.test_run_experiment_suite -v`
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from decision_model_experiments.experiment_runner import (
    EXPERIMENT_MODES,
    _current_player_y,
    build_arg_parser,
    main as run_episode_main,
    parse_args,
)
from decision_model_experiments.models import choice_probabilities


ACTIONS = ("U", "D", "S")
# Colors distinguish the agents, and the three Freeway actions, in the
# figures. They are presentation only; the JSON and CSV hold the numbers.
AGENT_COLORS = {
    "state": "#0072B2",
    "advisor": "#E69F00",
    "observer": "#009E73",
    "generic": "#CC79A7",
    "domain": "#56B4E9",
    "reasoning": "#F0E442",
}
ACTION_COLORS = {"U": "#0072B2", "D": "#D55E00", "S": "#009E73"}
# Agents compared unless --experiments is set. The reasoning actor is a
# separate full-think run and is not part of this default.
DEFAULT_EXPERIMENTS = ("state", "advisor", "observer", "generic", "domain")
COMPARISON_RULE = (
    "Player y, final score, and move distributions are grouped by environment "
    "seed. Scores in one group are from agents that played that same seed."
)


def runner_defaults():
    """Default episode settings, taken from the individual runner."""
    return build_arg_parser().parse_args(["--state"])


def environment_seed_choices():
    """Seed values accepted by `experiment_runner --seed`."""
    for action in build_arg_parser()._actions:
        if action.dest == "seed":
            return tuple(action.choices)
    raise RuntimeError("experiment runner has no --seed option")


def observation_player_y(observation):
    """Player row from a logged observation, or None when the log has no row.

    This is the same `state.player_states` value the runner gives the actor.
    A terminal observation can omit it; that missing row stays missing.
    """
    try:
        return _current_player_y(observation)
    except (TypeError, ValueError):
        return None


def format_number(value):
    """Compact decimal text for CSV cells and SVG attributes."""
    if value is None or isinstance(value, bool):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    text = f"{number:.6f}".rstrip("0").rstrip(".")
    return text if text not in {"", "-"} else "0"


def _plain_int(value):
    if value is None or isinstance(value, bool):
        return None
    if hasattr(value, "item"):
        value = value.item()
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _plain_float(value):
    if value is None or isinstance(value, bool):
        return None
    if hasattr(value, "item"):
        value = value.item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _plain_bool(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return value
    return None


# One saved episode is reduced to the three series the suite compares.
# The full prompts, observations, and model payloads stay in the episode log.


def player_y_points(episode):
    """Player y at the start and after each logged step that records a row.

    Turn 0 is the initial observation. Later turns use the observation after
    the action. A line in the figure joins only adjacent turns, so a missing
    observation is a gap rather than a filled-in position.
    """
    if not isinstance(episode, dict):
        return []
    points = []
    initial = observation_player_y(episode.get("initial_observation"))
    if initial is not None:
        points.append({
            "turn": 0,
            "player_y": initial,
            "source": "initial_observation",
        })
    for index, step in enumerate(episode.get("steps") or []):
        if not isinstance(step, dict):
            continue
        player_y = observation_player_y(step.get("observation_after"))
        if player_y is None:
            continue
        turn = _plain_int(step.get("turn"))
        if turn is None:
            turn = index + 1
        points.append({
            "turn": turn,
            "player_y": player_y,
            "source": "observation_after",
        })
    return points


def reward_fields(episode):
    """Final score and the summary fields needed to read it."""
    summary = episode.get("summary") if isinstance(episode, dict) else None
    if not isinstance(summary, dict):
        summary = {}
    error = summary.get("error")
    return {
        "final_score": _plain_float(summary.get("final_score")),
        "turns": _plain_int(summary.get("turns")),
        "collisions": _plain_int(summary.get("collisions")),
        "success": _plain_bool(summary.get("success")),
        "summary_error": None if error is None else str(error),
    }


def _step_probabilities(step):
    actor_result = step.get("actor_result") if isinstance(step, dict) else None
    if not isinstance(actor_result, dict):
        return None
    return choice_probabilities(actor_result.get("response"))


def move_distribution(episode):
    """Chosen-action counts and the mean logged U/D/S probabilities.

    The mean for an action uses only steps that logged a probability for it.
    A step with no distribution still counts toward the chosen action, and
    it does not change the mean.
    """
    counts = {action: 0 for action in ACTIONS}
    probability_sums = {action: 0.0 for action in ACTIONS}
    probability_counts = {action: 0 for action in ACTIONS}
    turns = []
    steps_with_probabilities = 0
    for index, step in enumerate(episode.get("steps") or []):
        if not isinstance(step, dict):
            continue
        action = str(step.get("action") or "").strip().upper()
        if action not in ACTIONS:
            action = None
        else:
            counts[action] += 1
        probabilities = _step_probabilities(step)
        logged = None
        if probabilities:
            logged = {}
            steps_with_probabilities += 1
            for name in ACTIONS:
                if name not in probabilities:
                    continue
                value = _plain_float(probabilities[name])
                if value is None:
                    continue
                logged[name] = value
                probability_sums[name] += value
                probability_counts[name] += 1
            if not logged:
                logged = None
                steps_with_probabilities -= 1
        turn = _plain_int(step.get("turn"))
        if turn is None:
            turn = index + 1
        turns.append({
            "turn": turn,
            "action": action,
            "probabilities": logged,
        })
    means = {}
    for action in ACTIONS:
        if probability_counts[action]:
            means[action] = probability_sums[action] / probability_counts[action]
        else:
            means[action] = None
    return {
        "steps": len(turns),
        "chosen_counts": counts,
        "probability_counts": probability_counts,
        "probabilities_available": steps_with_probabilities,
        "mean_probability": means,
        # Kept separate from the summary's turn count, which is also named turns.
        "turn_probabilities": turns,
    }


def _logged_experiment(episode):
    settings = episode.get("settings") if isinstance(episode, dict) else None
    if not isinstance(settings, dict):
        return None
    return settings.get("experiment") or settings.get("context_mode")


def exclusion_reason(run):
    """Why a finished run stays out of a same-seed comparison, or None."""
    episode = run.get("episode") if isinstance(run, dict) else None
    if not isinstance(episode, dict):
        return "no episode log"
    logged_seed = _plain_int(episode.get("requested_seed"))
    if logged_seed is None or logged_seed != int(run["seed"]):
        return "logged seed does not match the requested environment seed"
    if _logged_experiment(episode) != run["experiment"]:
        return "logged experiment does not match the requested agent"
    return None


def _empty_distribution():
    return {
        "steps": 0,
        "chosen_counts": {action: 0 for action in ACTIONS},
        "probability_counts": {action: 0 for action in ACTIONS},
        "probabilities_available": 0,
        "mean_probability": {action: None for action in ACTIONS},
        "turn_probabilities": [],
    }


def _agent_slot(run, experiment, seed):
    """One agent on one seed, with null measurements when it cannot be compared."""
    if run is None:
        slot = {
            "experiment": experiment,
            "seed": seed,
            "available": False,
            "exclusion_reason": "not run",
            "status": None,
            "error": None,
            "log_path": None,
            "real_seed": None,
            "points": [],
            **reward_fields(None),
            **_empty_distribution(),
        }
        return slot
    reason = exclusion_reason(run)
    base = {
        "experiment": experiment,
        "seed": seed,
        "available": reason is None,
        "exclusion_reason": reason,
        "status": run.get("status"),
        "error": run.get("error"),
        "log_path": run.get("log_path"),
        "real_seed": None,
        "points": [],
    }
    if reason is not None:
        return {**base, **reward_fields(None), **_empty_distribution()}
    episode = run["episode"]
    base["real_seed"] = _plain_int(episode.get("real_seed"))
    base["points"] = player_y_points(episode)
    return {**base, **reward_fields(episode), **move_distribution(episode)}


def distribution_measure(agents):
    """Which distribution the side-by-side figure draws for one seed.

    Mean model probability is used when any compared agent logged one.
    Otherwise the figure uses the share of chosen actions. Both sets of
    numbers remain in the JSON.
    """
    available = [agent for agent in agents if agent["available"]]
    for agent in available:
        if any(agent["mean_probability"][action] is not None for action in ACTIONS):
            return "mean_probability"
    if any(agent["steps"] for agent in available):
        return "chosen_share"
    return "none"


def build_comparison(runs, experiments, seeds):
    """Group player y, scores, and move distributions by environment seed."""
    by_key = {(run["experiment"], int(run["seed"])): run for run in runs}
    player_y = []
    rewards = []
    moves = []
    excluded = []
    for seed in seeds:
        reward_agents = []
        move_agents = []
        y_agents = []
        # Keep an explicit slot even for a missing run. A missing observation
        # must stay distinguishable from a measured score of zero.
        for experiment in experiments:
            slot = _agent_slot(by_key.get((experiment, int(seed))), experiment, int(seed))
            if not slot["available"]:
                excluded.append({
                    "experiment": experiment,
                    "seed": int(seed),
                    "log_path": slot["log_path"],
                    "status": slot["status"],
                    "error": slot["error"],
                    "reason": slot["exclusion_reason"],
                })
            y_agents.append({
                "experiment": experiment,
                "available": slot["available"],
                "exclusion_reason": slot["exclusion_reason"],
                "status": slot["status"],
                "error": slot["error"],
                "log_path": slot["log_path"],
                "real_seed": slot["real_seed"],
                "points": slot["points"],
            })
            reward_agents.append({
                "experiment": experiment,
                "available": slot["available"],
                "exclusion_reason": slot["exclusion_reason"],
                "status": slot["status"],
                "error": slot["error"],
                "log_path": slot["log_path"],
                "real_seed": slot["real_seed"],
                "final_score": slot["final_score"],
                "turns": slot["turns"],
                "collisions": slot["collisions"],
                "success": slot["success"],
                "summary_error": slot["summary_error"],
            })
            move_agents.append({
                "experiment": experiment,
                "available": slot["available"],
                "exclusion_reason": slot["exclusion_reason"],
                "status": slot["status"],
                "error": slot["error"],
                "log_path": slot["log_path"],
                "real_seed": slot["real_seed"],
                "steps": slot["steps"],
                "chosen_counts": slot["chosen_counts"],
                "probability_counts": slot["probability_counts"],
                "probabilities_available": slot["probabilities_available"],
                "mean_probability": slot["mean_probability"],
                "turns": slot["turn_probabilities"],
            })
        real_seeds = sorted({
            agent["real_seed"] for agent in reward_agents if agent["real_seed"] is not None
        })
        player_y.append({"seed": int(seed), "agents": y_agents})
        rewards.append({
            "seed": int(seed),
            "real_seeds": real_seeds,
            "real_seed_mismatch": len(real_seeds) > 1,
            "agents": reward_agents,
        })
        moves.append({
            "seed": int(seed),
            "figure_measure": distribution_measure(move_agents),
            "agents": move_agents,
        })
    return {
        "comparison_rule": COMPARISON_RULE,
        "player_y": player_y,
        "rewards_by_seed": rewards,
        "move_distributions_by_seed": moves,
        "excluded_runs": excluded,
    }


# Figures are a view of comparison.json. A missing agent is an empty slot
# on that seed, not a zero score or a zero probability.


class Svg:
    """Small SVG builder for the three comparison figures."""

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.parts = []

    def add(self, text):
        self.parts.append(text)

    def text(self, x, y, content, size=13, anchor="start", weight="normal", fill="#222222"):
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'font-family="sans-serif" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}">{escape(str(content))}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke="#dddddd", width=1):
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"/>'
        )

    def rect(self, x, y, width, height, fill, attrs=""):
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(width, 0):.1f}" '
            f'height="{max(height, 0):.1f}" fill="{fill}" {attrs}/>'
        )

    def circle(self, x, y, radius, fill, attrs=""):
        self.add(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{fill}" {attrs}/>'
        )

    def polyline(self, points, stroke, attrs=""):
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.add(
            f'<polyline points="{coords}" fill="none" stroke="{stroke}" '
            f'stroke-width="2" {attrs}/>'
        )

    def render(self, title):
        body = "\n".join(self.parts)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}">\n'
            f"<title>{escape(title)}</title>\n"
            '<rect width="100%" height="100%" fill="#ffffff"/>\n'
            f"{body}\n</svg>\n"
        )


def _scale(value, src_min, src_max, dst_min, dst_max):
    if src_max == src_min:
        return (dst_min + dst_max) / 2
    return dst_min + (value - src_min) * (dst_max - dst_min) / (src_max - src_min)


def _adjacent_segments(points):
    """Split the series where a turn is missing so the line is not interpolated."""
    ordered = sorted(points, key=lambda item: item["turn"])
    segments = []
    current = []
    previous = None
    for point in ordered:
        if previous is not None and point["turn"] != previous + 1:
            if current:
                segments.append(current)
            current = []
        current.append(point)
        previous = point["turn"]
    if current:
        segments.append(current)
    return segments


def _axis_box(svg, left, top, right, bottom):
    svg.line(left, top, left, bottom, stroke="#333333")
    svg.line(left, bottom, right, bottom, stroke="#333333")


def _agent_color(experiment):
    return AGENT_COLORS.get(experiment, "#666666")


def _attr(pairs):
    return " ".join(
        f'{name}="{escape(str(value), quote=True)}"' for name, value in pairs
    )


def render_player_y_svg(seed, experiments, agents):
    """One line per agent for a single environment seed."""
    width = 880
    height = 460
    svg = Svg(width, height)
    title = f"Player y over time (environment seed {seed})"
    svg.text(56, 28, title, size=16, weight="bold")
    left, right, top, bottom = 64, width - 180, 58, height - 58
    points = [point for agent in agents if agent["available"] for point in agent["points"]]
    y_values = [point["player_y"] for point in points]
    y_min = min([0, *y_values]) if y_values else 0
    y_max = max([9, *y_values]) if y_values else 9
    turns = [point["turn"] for point in points]
    x_min = 0
    x_max = max(turns) if turns else 1
    if x_max == x_min:
        x_max += 1

    def sx(turn):
        return _scale(turn, x_min, x_max, left, right)

    def sy(player_y):
        return _scale(player_y, y_min, y_max, bottom, top)

    for tick in range(int(y_min), int(y_max) + 1):
        y = sy(tick)
        svg.line(left, y, right, y)
        svg.text(left - 8, y + 4, tick, size=11, anchor="end", fill="#444444")
    x_span = x_max - x_min
    x_step = 1 if x_span <= 12 else max(1, round(x_span / 6))
    for tick in range(x_min, x_max + 1, x_step):
        x = sx(tick)
        svg.line(x, top, x, bottom)
        svg.text(x, bottom + 18, tick, size=11, anchor="middle", fill="#444444")
    _axis_box(svg, left, top, right, bottom)
    svg.text((left + right) / 2, height - 14, "turn", size=12, anchor="middle", fill="#444444")
    for agent in agents:
        color = _agent_color(agent["experiment"])
        attrs = _attr([("data-experiment", agent["experiment"]), ("data-seed", seed)])
        if not agent["available"] or not agent["points"]:
            continue
        for segment in _adjacent_segments(agent["points"]):
            coords = [(sx(point["turn"]), sy(point["player_y"])) for point in segment]
            if len(coords) >= 2:
                svg.polyline(coords, color, attrs=attrs)
        for point in agent["points"]:
            point_attrs = _attr([
                ("data-experiment", agent["experiment"]),
                ("data-seed", seed),
                ("data-turn", point["turn"]),
                ("data-player-y", point["player_y"]),
            ])
            svg.circle(sx(point["turn"]), sy(point["player_y"]), 3.5, color, attrs=point_attrs)
    legend_x = right + 16
    svg.text(legend_x, top + 4, "agent", size=12, weight="bold")
    for index, experiment in enumerate(experiments):
        agent = next(item for item in agents if item["experiment"] == experiment)
        y = top + 28 + index * 22
        svg.rect(legend_x, y - 10, 14, 14, _agent_color(experiment), attrs=_attr([
            ("data-experiment", experiment),
            ("data-seed", seed),
            ("data-missing", "false" if agent["available"] and agent["points"] else "true"),
        ]))
        label = experiment if agent["available"] and agent["points"] else f"{experiment} (no positions)"
        svg.text(legend_x + 20, y + 2, label, size=12)
    return svg.render(title)


def render_rewards_svg(seeds, experiments, rewards_by_seed):
    """Grouped bars: each group is one environment seed."""
    height = 480
    width = max(880, 200 + len(seeds) * max(140, len(experiments) * 40))
    svg = Svg(width, height)
    title = "Final score by agent, grouped by environment seed"
    svg.text(56, 28, title, size=16, weight="bold")
    svg.text(56, 48, "Each group compares agents from the same environment seed.", size=12, fill="#444444")
    left, right, top, bottom = 64, width - 180, 78, height - 72
    lookup = {
        (group["seed"], agent["experiment"]): agent
        for group in rewards_by_seed
        for agent in group["agents"]
    }
    scores = [
        agent["final_score"]
        for agent in lookup.values()
        if agent["available"] and agent["final_score"] is not None
    ]
    y_min = 0 if not scores or min(scores) >= 0 else min(scores)
    y_max = max(scores) * 1.1 if scores and max(scores) > 0 else 1
    if scores and min(scores) < 0:
        y_max = max(y_max, 0)
        if y_max == y_min:
            y_max = y_min + 1

    def sy(score):
        return _scale(score, y_min, y_max, bottom, top)

    tick_count = 5
    for index in range(tick_count + 1):
        value = y_min + (y_max - y_min) * index / tick_count
        y = sy(value)
        svg.line(left, y, right, y)
        svg.text(left - 8, y + 4, format_number(value), size=11, anchor="end", fill="#444444")
    _axis_box(svg, left, top, right, bottom)
    zero = sy(0)
    svg.line(left, zero, right, zero, stroke="#333333")
    if not seeds:
        svg.text(left + 8, (top + bottom) / 2, "No seeds were requested.", size=13)
    group_width = (right - left) / max(len(seeds), 1)
    for seed_index, seed in enumerate(seeds):
        group_x = left + seed_index * group_width
        svg.text(group_x + group_width / 2, bottom + 22, f"seed {seed}", size=12, anchor="middle")
        inner = group_width * 0.82
        bar_width = inner / max(len(experiments), 1)
        origin = group_x + (group_width - inner) / 2
        for exp_index, experiment in enumerate(experiments):
            agent = lookup.get((int(seed), experiment))
            x = origin + exp_index * bar_width
            score = None if agent is None or not agent["available"] else agent["final_score"]
            if score is None:
                svg.add(f'<g {_attr([("data-seed", seed), ("data-experiment", experiment), ("data-missing", "true")])}></g>')
                continue
            y = sy(score)
            bar_top = min(y, zero)
            bar_height = abs(zero - y)
            attrs = _attr([
                ("data-seed", seed),
                ("data-experiment", experiment),
                ("data-score", format_number(score)),
                ("data-status", agent["status"] or ""),
            ])
            svg.add(f"<g {attrs}>")
            svg.rect(x + 2, bar_top, max(bar_width - 4, 1), bar_height, _agent_color(experiment))
            svg.text(x + bar_width / 2, bar_top - 4, format_number(score), size=10, anchor="middle")
            svg.add("</g>")
    legend_x = right + 16
    svg.text(legend_x, top + 4, "agent", size=12, weight="bold")
    for index, experiment in enumerate(experiments):
        y = top + 28 + index * 22
        svg.rect(legend_x, y - 10, 14, 14, _agent_color(experiment))
        svg.text(legend_x + 20, y + 2, experiment, size=12)
    svg.text(left, height - 16, "final score", size=12, fill="#444444")
    return svg.render(title)


def _distribution_value(agent, measure, action):
    if not agent["available"]:
        return None
    if measure == "mean_probability":
        return agent["mean_probability"].get(action)
    steps = agent["steps"]
    if not steps:
        return None
    return agent["chosen_counts"][action] / steps


def render_move_distribution_svg(seed, experiments, agents, measure):
    """Agents beside each other, with U, D, and S inside each agent."""
    height = 480
    width = max(880, 200 + len(experiments) * 150)
    svg = Svg(width, height)
    if measure == "mean_probability":
        subtitle = "Mean model probability of U, D, and S."
        y_label = "mean probability"
    elif measure == "chosen_share":
        subtitle = "Share of chosen actions. This seed logged no model probabilities."
        y_label = "chosen action share"
    else:
        subtitle = "This seed has no move distribution to compare."
        y_label = "probability"
    title = f"Move distribution by agent (environment seed {seed})"
    svg.text(56, 28, title, size=16, weight="bold")
    svg.text(56, 48, subtitle, size=12, fill="#444444")
    left, right, top, bottom = 64, width - 180, 78, height - 72
    y_min, y_max = 0, 1

    def sy(value):
        return _scale(value, y_min, y_max, bottom, top)

    for index in range(5):
        value = index / 4
        y = sy(value)
        svg.line(left, y, right, y)
        svg.text(left - 8, y + 4, format_number(value), size=11, anchor="end", fill="#444444")
    _axis_box(svg, left, top, right, bottom)
    group_width = (right - left) / max(len(experiments), 1)
    for exp_index, experiment in enumerate(experiments):
        agent = next(item for item in agents if item["experiment"] == experiment)
        group_x = left + exp_index * group_width
        svg.text(group_x + group_width / 2, bottom + 22, experiment, size=12, anchor="middle")
        if not agent["available"] or measure == "none":
            svg.add(f'<g {_attr([("data-seed", seed), ("data-experiment", experiment), ("data-missing", "true")])}></g>')
            continue
        inner = group_width * 0.78
        bar_width = inner / len(ACTIONS)
        origin = group_x + (group_width - inner) / 2
        for action_index, action in enumerate(ACTIONS):
            value = _distribution_value(agent, measure, action)
            if value is None:
                continue
            x = origin + action_index * bar_width
            y = sy(value)
            attrs = _attr([
                ("data-seed", seed),
                ("data-experiment", experiment),
                ("data-action", action),
                ("data-measure", measure),
                ("data-value", format_number(value)),
            ])
            svg.add(f"<g {attrs}>")
            svg.rect(x + 2, y, max(bar_width - 4, 1), bottom - y, ACTION_COLORS[action])
            svg.add("</g>")
    legend_x = right + 16
    svg.text(legend_x, top + 4, "action", size=12, weight="bold")
    for index, action in enumerate(ACTIONS):
        y = top + 28 + index * 22
        svg.rect(legend_x, y - 10, 14, 14, ACTION_COLORS[action])
        svg.text(legend_x + 20, y + 2, action, size=12)
    svg.text(left, height - 16, y_label, size=12, fill="#444444")
    return svg.render(title)


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format_number(value)
    return str(value).replace("\n", " ")


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _csv_cell(row.get(name)) for name in fieldnames})


def _player_y_rows(comparison):
    rows = []
    for group in comparison["player_y"]:
        for agent in group["agents"]:
            if not agent["points"]:
                rows.append({
                    "seed": group["seed"],
                    "experiment": agent["experiment"],
                    "real_seed": agent["real_seed"],
                    "turn": None,
                    "player_y": None,
                    "source": None,
                    "status": agent["status"],
                    "error": agent["error"] or agent["exclusion_reason"],
                    "log_path": agent["log_path"],
                })
                continue
            for point in agent["points"]:
                rows.append({
                    "seed": group["seed"],
                    "experiment": agent["experiment"],
                    "real_seed": agent["real_seed"],
                    "turn": point["turn"],
                    "player_y": point["player_y"],
                    "source": point["source"],
                    "status": agent["status"],
                    "error": agent["error"],
                    "log_path": agent["log_path"],
                })
    return rows


def _reward_rows(comparison):
    rows = []
    for group in comparison["rewards_by_seed"]:
        for agent in group["agents"]:
            rows.append({
                "seed": group["seed"],
                "experiment": agent["experiment"],
                "final_score": agent["final_score"],
                "turns": agent["turns"],
                "collisions": agent["collisions"],
                "success": agent["success"],
                "real_seed": agent["real_seed"],
                "real_seed_mismatch": group["real_seed_mismatch"],
                "status": agent["status"],
                "error": agent["error"] or agent["exclusion_reason"],
                "log_path": agent["log_path"],
            })
    return rows


def _move_rows(comparison):
    summary = []
    by_turn = []
    for group in comparison["move_distributions_by_seed"]:
        for agent in group["agents"]:
            if not agent["available"]:
                summary.append({
                    "seed": group["seed"],
                    "experiment": agent["experiment"],
                    "action": None,
                    "mean_probability": None,
                    "probability_count": None,
                    "chosen_count": None,
                    "chosen_share": None,
                    "steps": None,
                    "probabilities_available": None,
                    "figure_measure": group["figure_measure"],
                    "status": agent["status"],
                    "error": agent["error"] or agent["exclusion_reason"],
                })
                continue
            steps = agent["steps"]
            for action in ACTIONS:
                chosen = agent["chosen_counts"][action]
                summary.append({
                    "seed": group["seed"],
                    "experiment": agent["experiment"],
                    "action": action,
                    "mean_probability": agent["mean_probability"][action],
                    "probability_count": agent["probability_counts"][action],
                    "chosen_count": chosen,
                    "chosen_share": (chosen / steps) if steps else None,
                    "steps": steps,
                    "probabilities_available": agent["probabilities_available"],
                    "figure_measure": group["figure_measure"],
                    "status": agent["status"],
                    "error": agent["error"],
                })
            for turn in agent["turns"]:
                probabilities = turn["probabilities"] or {}
                by_turn.append({
                    "seed": group["seed"],
                    "experiment": agent["experiment"],
                    "turn": turn["turn"],
                    "chosen_action": turn["action"],
                    "probability_u": probabilities.get("U"),
                    "probability_d": probabilities.get("D"),
                    "probability_s": probabilities.get("S"),
                })
    return summary, by_turn


def write_suite_results(results_dir, comparison, suite_info, runs):
    """Write the comparison files. Episode logs are referenced, not copied."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    experiments = list(suite_info["experiments"])
    seeds = list(suite_info["environment_seeds"])
    figure_paths = []
    reward_name = "figures/rewards_by_seed.svg"
    (results_dir / reward_name).write_text(
        render_rewards_svg(seeds, experiments, comparison["rewards_by_seed"]),
        encoding="utf-8",
    )
    figure_paths.append(reward_name)
    for group in comparison["player_y"]:
        name = f"figures/player_y_seed_{group['seed']}.svg"
        (results_dir / name).write_text(
            render_player_y_svg(group["seed"], experiments, group["agents"]),
            encoding="utf-8",
        )
        figure_paths.append(name)
    for group in comparison["move_distributions_by_seed"]:
        name = f"figures/move_distribution_seed_{group['seed']}.svg"
        (results_dir / name).write_text(
            render_move_distribution_svg(
                group["seed"], experiments, group["agents"], group["figure_measure"],
            ),
            encoding="utf-8",
        )
        figure_paths.append(name)
    _write_json(results_dir / "comparison.json", comparison)
    _write_csv(
        results_dir / "player_y.csv",
        ["seed", "experiment", "real_seed", "turn", "player_y", "source", "status", "error", "log_path"],
        _player_y_rows(comparison),
    )
    _write_csv(
        results_dir / "rewards_by_seed.csv",
        [
            "seed", "experiment", "final_score", "turns", "collisions", "success",
            "real_seed", "real_seed_mismatch", "status", "error", "log_path",
        ],
        _reward_rows(comparison),
    )
    move_summary, move_turns = _move_rows(comparison)
    _write_csv(
        results_dir / "move_distributions.csv",
        [
            "seed", "experiment", "action", "mean_probability", "probability_count",
            "chosen_count", "chosen_share", "steps", "probabilities_available",
            "figure_measure", "status", "error",
        ],
        move_summary,
    )
    _write_csv(
        results_dir / "move_probabilities_by_turn.csv",
        [
            "seed", "experiment", "turn", "chosen_action",
            "probability_u", "probability_d", "probability_s",
        ],
        move_turns,
    )
    excluded_keys = {
        (item["experiment"], item["seed"]) for item in comparison["excluded_runs"]
    }
    manifest = {
        "comparison_rule": COMPARISON_RULE,
        "suite_timestamp": suite_info["suite_timestamp"],
        "results_dir": str(results_dir),
        "log_dir": suite_info["log_dir"],
        "settings": {
            "experiments": experiments,
            "environment_seeds": seeds,
            "model": suite_info["model"],
            "decision_model": suite_info["decision_model"],
            "model_seed": suite_info["model_seed"],
            "time_pressure": suite_info["time_pressure"],
            "observer_tokens": suite_info["observer_tokens"],
            "thinking": suite_info["thinking"],
            "board": suite_info["board"],
            "render": suite_info["render"],
        },
        "runs": [
            {
                "experiment": run["experiment"],
                "seed": run["seed"],
                "log_path": run["log_path"],
                "status": run["status"],
                "error": run["error"],
                "included_in_comparison": (run["experiment"], run["seed"]) not in excluded_keys,
            }
            for run in runs
        ],
        "excluded_runs": comparison["excluded_runs"],
        "artifacts": {
            "comparison": "comparison.json",
            "player_y_csv": "player_y.csv",
            "rewards_by_seed_csv": "rewards_by_seed.csv",
            "move_distributions_csv": "move_distributions.csv",
            "move_probabilities_by_turn_csv": "move_probabilities_by_turn.csv",
            "figures": figure_paths,
        },
    }
    _write_json(results_dir / "manifest.json", manifest)
    return manifest


def format_reward_report(comparison):
    """Text table of final scores, one block per environment seed."""
    lines = [COMPARISON_RULE, "Final scores by environment seed:"]
    if not comparison["rewards_by_seed"]:
        lines.append("No seeds were requested.")
    for group in comparison["rewards_by_seed"]:
        lines.append(f"Seed {group['seed']}")
        for agent in group["agents"]:
            if not agent["available"] or agent["final_score"] is None:
                reason = agent["exclusion_reason"] or agent["error"] or "no score"
                lines.append(f"  {agent['experiment']:<10} unavailable ({reason})")
                continue
            status = "" if agent["status"] == "completed" else f" [{agent['status']}]"
            lines.append(f"  {agent['experiment']:<10} {format_number(agent['final_score'])}{status}")
        if group["real_seed_mismatch"]:
            lines.append(f"  real seeds differ: {group['real_seeds']}")
    return "\n".join(lines)


# The suite plans every episode with the individual runner's parser, then
# calls that runner. Comparison files are written even when a later episode fails.


def build_episode_argv(args, experiment, seed, log_path):
    """Argv for one `experiment_runner` episode. One agent and one seed."""
    if experiment not in EXPERIMENT_MODES:
        raise ValueError(f"unknown experiment {experiment!r}")
    return [
        f"--{experiment}",
        "--seed", str(seed),
        "--model", args.model,
        "--decision-model", args.decision_model,
        "--model-seed", str(args.model_seed),
        "--time-pressure", str(args.time_pressure),
        "--observer-tokens", str(args.observer_tokens),
        "--thinking", args.thinking,
        "--board", args.board,
        "--log-path", str(log_path),
        "--render" if args.render else "--no-render",
    ]


def episode_log_path(log_dir, experiment, seed, stamp):
    """Episode log name. The runner still refuses to overwrite this path."""
    return (
        Path(log_dir) / f"decision_model_{experiment}_seed{seed}_{stamp}.json"
    ).resolve()


def parse_suite_args(argv=None):
    """Suite CLI. Episode defaults match the individual runner except the window."""
    defaults = runner_defaults()
    parser = argparse.ArgumentParser(
        description=(
            "Run each decision-model agent on the same environment seeds. "
            "Episode JSON logs stay in the log directory. Player y, same-seed "
            "scores, and move distributions are written to a results directory. "
            "One episode is still python -m decision_model_experiments.experiment_runner."
        ),
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=EXPERIMENT_MODES,
        default=list(DEFAULT_EXPERIMENTS),
        help="Agents to compare. Default: state advisor observer generic domain. "
             "Add reasoning to let Qwen choose each move itself.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=environment_seed_choices(),
        required=True,
        help="Environment seeds. Every agent plays each seed. "
             "The model sampling seed stays --model-seed for the whole suite.",
    )
    parser.add_argument("--model", default=defaults.model)
    parser.add_argument("--decision-model", default=defaults.decision_model, dest="decision_model")
    parser.add_argument("--model-seed", type=int, default=defaults.model_seed, dest="model_seed")
    parser.add_argument("--time-pressure", type=int, default=defaults.time_pressure)
    parser.add_argument(
        "--observer-tokens", "-x", type=int, default=defaults.observer_tokens, dest="observer_tokens",
    )
    parser.add_argument("--thinking", choices=["off", "on"], default=defaults.thinking)
    parser.add_argument("--board", choices=["full", "structured"], default=defaults.board)
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the pygame window for each episode. The suite leaves the "
             "window off unless this is set. A single experiment_runner episode "
             "still opens the window by default.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory for episode JSON logs. Default: the repository logs directory.",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="New directory for comparison JSON, CSV, and SVG. Refuses an existing path. "
             "Default: results/decision_model_suite_<timestamp>/.",
    )
    args = parser.parse_args(argv)
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("each environment seed must appear once")
    if len(args.experiments) != len(set(args.experiments)):
        parser.error("each agent must appear once")
    if args.results_dir is not None and Path(args.results_dir).exists():
        parser.error(f"results directory already exists: {args.results_dir}")
    return args


def _repository_root():
    return Path(__file__).resolve().parents[1]


def _read_episode(path):
    path = Path(path)
    if not path.is_file():
        return None, None
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _combine_error(message, read_error):
    if read_error:
        return f"{message}; {read_error}"
    return message


def _run_status(episode, error):
    if not isinstance(episode, dict):
        return "failed", error or "no episode log"
    if error:
        return "failed", error
    summary = episode.get("summary") if isinstance(episode.get("summary"), dict) else {}
    summary_error = summary.get("error")
    if summary_error:
        return "failed", str(summary_error)
    return "completed", None


def _record(experiment, seed, log_path, episode, error):
    status, status_error = _run_status(episode, error)
    return {
        "experiment": experiment,
        "seed": int(seed),
        "log_path": str(log_path),
        "status": status,
        "error": status_error,
        "episode": episode if isinstance(episode, dict) else None,
    }


def _suite_info(args, results_dir, log_dir, stamp):
    return {
        "suite_timestamp": stamp,
        "experiments": list(args.experiments),
        "environment_seeds": [int(seed) for seed in args.seeds],
        "model": args.model,
        "decision_model": args.decision_model,
        "model_seed": args.model_seed,
        "time_pressure": args.time_pressure,
        "observer_tokens": args.observer_tokens,
        "thinking": args.thinking,
        "board": args.board,
        "render": bool(args.render),
        "results_dir": str(results_dir),
        "log_dir": str(log_dir),
    }


def main(argv=None, run_episode=None, stamp=None):
    """Run the suite. Returns 0 when every episode completed, and 1 otherwise.

    `run_episode` and `stamp` let tests supply a stub runner and fixed log
    names. The command-line entry point uses the real runner and the clock.
    """
    if run_episode is None:
        run_episode = run_episode_main
    args = parse_suite_args(argv)
    if stamp is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.results_dir:
        results_dir = Path(args.results_dir).resolve()
    else:
        results_dir = _repository_root() / "results" / f"decision_model_suite_{stamp}"
    log_dir = Path(args.log_dir).resolve() if args.log_dir else _repository_root() / "logs"
    planned = []
    for seed in args.seeds:
        for experiment in args.experiments:
            log_path = episode_log_path(log_dir, experiment, seed, stamp)
            episode_argv = build_episode_argv(args, experiment, seed, log_path)
            # Same parser as a one-off episode, including the refusal to overwrite a log.
            parse_args(episode_argv)
            planned.append((experiment, int(seed), log_path, episode_argv))
    if results_dir.exists():
        print(f"Results directory already exists: {results_dir}", file=sys.stderr)
        return 2
    results_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Suite: {len(args.experiments)} agents x {len(args.seeds)} seeds "
        f"= {len(planned)} episodes",
        flush=True,
    )
    print(f"Episode logs: {log_dir}", flush=True)
    print(f"Results: {results_dir}", flush=True)
    runs = []
    interrupted = False
    info = _suite_info(args, results_dir, log_dir, stamp)
    try:
        for experiment, seed, log_path, episode_argv in planned:
            print(f"Running {experiment} on environment seed {seed}", flush=True)
            try:
                episode = run_episode(episode_argv)
            except KeyboardInterrupt:
                episode, read_error = _read_episode(log_path)
                runs.append(_record(
                    experiment, seed, log_path, episode,
                    _combine_error("KeyboardInterrupt", read_error),
                ))
                interrupted = True
                break
            except Exception as exc:
                episode, read_error = _read_episode(log_path)
                runs.append(_record(
                    experiment, seed, log_path, episode,
                    _combine_error(f"{type(exc).__name__}: {exc}", read_error),
                ))
                print(f"Episode failed: {experiment} seed {seed}: {exc}", flush=True)
            else:
                read_error = None
                if not isinstance(episode, dict):
                    episode, read_error = _read_episode(log_path)
                runs.append(_record(experiment, seed, log_path, episode, read_error))
                print(f"Episode log: {log_path}", flush=True)
    finally:
        comparison = build_comparison(runs, args.experiments, args.seeds)
        manifest = write_suite_results(results_dir, comparison, info, runs)
    print(format_reward_report(comparison), flush=True)
    print(f"Results folder: {results_dir}", flush=True)
    for figure in manifest["artifacts"]["figures"]:
        print(f"  {results_dir / figure}", flush=True)
    if interrupted:
        print("Suite interrupted. Results cover the episodes that already finished.", flush=True)
        raise KeyboardInterrupt
    mismatched_seeds = any(
        group["real_seed_mismatch"] for group in comparison["rewards_by_seed"]
    )
    if any(run["status"] != "completed" for run in runs) or comparison["excluded_runs"] or mismatched_seeds:
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

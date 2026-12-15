"""Summarize the Think Earlier ablation run (12 live games, speed 1000, B=1000).

Reads the ablation JSONL (one record per case) and writes to --out:
  ablation_cases.csv    one row per arm and game: crossed, turns to goal, crashes,
                        max height, tokens, model calls, plan moves dropped
  ablation_summary.csv  one row per arm: crossings out of games, mean crashes,
                        tokens and calls, and the paired comparison with Think Earlier
  ablation.png          crossings and crashes per arm

Usage:
  python -m anticipate.analysis.summarize_ablation --results ablation.jsonl --out anticipate/results/ablation
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ARMS = ("fixed_budget", "anticipatory", "anticipatory_nowboard", "anticipatory_periodic")
LABELS = {
    "fixed_budget": "Think Now",
    "anticipatory": "Think Earlier",
    "anticipatory_nowboard": "No forecast board",
    "anticipatory_periodic": "No hazard trigger",
}
REFERENCE = "anticipatory"


def load(path):
    rows = []
    with open(path) as stream:
        lines = stream.readlines()
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") != "finished":
            continue
        config, score, turns = record["config"], record["score"], record["rows"]
        rows.append(dict(
            arm=config["condition"], game=f"{config['difficulty']}{config['seed']}",
            speed=config["speed"], B=config["B"], variant=config["variant"],
            crossed=bool(score["reached_goal"]), turns_to_goal=score["turns_to_goal"],
            crashes=score["crashes"], max_height=score["max_height"],
            tokens=sum(turn["tokens"] for turn in turns),
            calls=sum(turn["model_calls"] for turn in turns),
            llm_requests=sum(turn["job"] is not None for turn in turns),
            plan_moves_played=sum(turn["source"] == "plan" for turn in turns),
            plan_moves_dropped=turns[-1]["plan_dropped"] if turns else 0,
        ))
    return pd.DataFrame(rows)


def summarize(frame):
    games = sorted(frame.game.unique())
    reference = frame[frame.arm == REFERENCE].set_index("game")
    out = []
    for arm in [a for a in ARMS if a in set(frame.arm)]:
        g = frame[frame.arm == arm].set_index("game")
        row = dict(
            arm=arm, label=LABELS[arm], games=len(g), crossed=int(g.crossed.sum()),
            mean_crashes=round(g.crashes.mean(), 2), mean_max_height=round(g.max_height.mean(), 2),
            mean_turns_to_goal=round(g.turns_to_goal.dropna().mean(), 2) if g.crossed.any() else None,
            mean_tokens=round(g.tokens.mean()), mean_calls=round(g.calls.mean(), 1),
            mean_llm_requests=round(g.llm_requests.mean(), 1),
        )
        if arm != REFERENCE and len(reference):
            shared = g.index.intersection(reference.index)
            row.update(
                paired_games=len(shared),
                crossed_only_here=int((g.crossed[shared] & ~reference.crossed[shared]).sum()),
                crossed_only_think_earlier=int((~g.crossed[shared] & reference.crossed[shared]).sum()),
                mean_crash_diff_vs_think_earlier=round(
                    (g.crashes[shared] - reference.crashes[shared]).mean(), 2),
            )
        out.append(row)
    return pd.DataFrame(out), games


def add_scripted(summary, path):
    """Append the no-model fixed-retreat control (scripted_retreat.py) as a reference row."""
    live = pd.read_csv(path).query("mode == 'live'")
    row = dict(arm="scripted_retreat", label="Fixed retreat\n(no model)", games=len(live),
               crossed=int(live.crossed.sum()), mean_crashes=round(live.crashes.mean(), 2))
    return pd.concat([summary, pd.DataFrame([row])], ignore_index=True)


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    palette = {"fixed_budget": "#8a8a8a", "anticipatory": "#2b6cb0", "anticipatory_nowboard": "#c05621",
               "anticipatory_periodic": "#6b8e23", "scripted_retreat": "#ffffff"}
    colors = [palette[arm] for arm in summary.arm]
    hatch = ["//" if arm == "scripted_retreat" else "" for arm in summary.arm]
    x = range(len(summary))
    axes[0].bar(x, summary.crossed, color=colors, edgecolor="#555555", hatch=hatch, linewidth=0.6)
    axes[0].set_ylim(0, summary.games.max())
    axes[0].set_ylabel("Games crossed")
    axes[0].set_title(f"Crossings (of {summary.games.max()} games)", loc="left", fontsize=9)
    for i, v in zip(x, summary.crossed):
        axes[0].text(i, v + 0.2, str(v), ha="center", fontsize=8)
    axes[1].bar(x, summary.mean_crashes, color=colors, edgecolor="#555555", hatch=hatch, linewidth=0.6)
    axes[1].set_ylabel("Crashes per game")
    axes[1].set_title("Crashes, lower = better", loc="left", fontsize=9)
    for ax in axes:
        ax.set_xticks(list(x), summary.label, rotation=20, ha="right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", default=Path("anticipate/results/ablation"), type=Path)
    parser.add_argument("--scripted", type=Path, help="scripted_retreat.csv to draw as a no-model reference bar")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = load(args.results)
    frame.sort_values(["arm", "game"]).to_csv(args.out / "ablation_cases.csv", index=False)
    summary, games = summarize(frame)
    summary.to_csv(args.out / "ablation_summary.csv", index=False)
    plot(add_scripted(summary, args.scripted) if args.scripted else summary, args.out / "ablation.png")
    print(summary.to_string(index=False))
    print(f"{len(frame)} finished cases over {len(games)} games -> {args.out}")


if __name__ == "__main__":
    main()

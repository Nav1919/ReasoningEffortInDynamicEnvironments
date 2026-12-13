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
    for line in open(path):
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


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    colors = ["#8a8a8a", "#2b6cb0", "#c05621", "#6b8e23"][:len(summary)]
    x = range(len(summary))
    axes[0].bar(x, summary.crossed, color=colors)
    axes[0].set_ylim(0, summary.games.max())
    axes[0].set_ylabel("Games crossed")
    axes[0].set_title(f"Crossings (of {summary.games.max()} games)", loc="left", fontsize=9)
    for i, v in zip(x, summary.crossed):
        axes[0].text(i, v + 0.2, str(v), ha="center", fontsize=8)
    axes[1].bar(x, summary.mean_crashes, color=colors)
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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = load(args.results)
    frame.sort_values(["arm", "game"]).to_csv(args.out / "ablation_cases.csv", index=False)
    summary, games = summarize(frame)
    summary.to_csv(args.out / "ablation_summary.csv", index=False)
    plot(summary, args.out / "ablation.png")
    print(summary.to_string(index=False))
    print(f"{len(frame)} finished cases over {len(games)} games -> {args.out}")


if __name__ == "__main__":
    main()

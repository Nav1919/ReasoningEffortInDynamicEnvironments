# Turn the saved aggregate into figures for the frozen and live comparisons.
# Run python -m anticipate.analysis.plot_final --agg final_agg.json --out PATH. Requires
# Matplotlib and an existing summary, without inference.
# Added regression coverage: anticipate/tests/test_reporting.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75).

"""Plot the final Think Now vs. Think Earlier results from final_agg.json.

Writes three slide-sized PNGs (13.33 x 6.4-7 in):
  fig_A_frozen_think_now_vs_earlier.png   crashes and height gain on 100 saved trap states
  fig_B_live_games_think_now_vs_earlier.png   games crossed and crashes in 12 full games
  fig_C_all_conditions_live.png           games crossed for every condition, both speeds

Usage:
  python -m anticipate.analysis.plot_final --agg anticipate/results/final/final_agg.json --out anticipate/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NOW, EARLY = "#8a8f98", "#2a6fdb"
SETTINGS = [(1000, 1000), (1000, 2000), (250, 1000), (250, 2000)]   # (speed, budget)
XLABELS = ["medium\n1k", "medium\n2k", "fast\n1k", "fast\n2k"]
CONDITIONS = [("code_planner", "Code search (ref.)"), ("anticipatory_2000", "Think earlier, 2k"),
              ("anticipatory_1000", "Think earlier, 1k"), ("reflex_only", "Default rule (ref.)"),
              ("full_thinking", "Full thinking"), ("fixed_budget_2000", "Think now, 2k"),
              ("fixed_budget_1000", "Think now, 1k"), ("time_window", "Fits-one-turn budget"),
              ("instant", "No thinking")]


def style():
    plt.rcParams.update({
        "font.size": 20, "axes.titlesize": 24, "axes.labelsize": 20, "xtick.labelsize": 18,
        "ytick.labelsize": 18, "legend.fontsize": 18, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def letter(ax, text):
    ax.text(-0.16, 1.04, text, transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom")


def paired_bars(ax, agg, mode, metric, scale=1.0):
    x, width = np.arange(len(SETTINGS)), 0.34
    for offset, cond, colour, label in [(-width / 2, "fixed_budget", NOW, "Think now"),
                                        (width / 2, "anticipatory", EARLY, "Think earlier")]:
        mean, low, high = np.array([agg[mode][f"{cond}_{b}|{s}"][metric] for s, b in SETTINGS], float).T * scale
        ax.bar(x + offset, mean, width, color=colour, label=label)
        ax.errorbar(x + offset, mean, yerr=[mean - low, high - mean], fmt="none", ecolor="k", lw=1.5, capsize=4)
    ax.set_xticks(x, XLABELS)
    ax.set_xlabel("Game speed, thinking budget")


def figure_a(agg, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.4), gridspec_kw=dict(wspace=0.4))
    paired_bars(a1, agg, "frozen", "crashes")
    a1.set_ylabel("Crashes per 10 turns"); a1.set_title("Fewer crashes", pad=12); a1.legend(loc="upper right")
    paired_bars(a2, agg, "frozen", "gain")
    a2.axhline(0, color="0.5", lw=1); a2.set_ylabel("Height gained in 10 turns"); a2.set_title("Height: better or tied", pad=12)
    letter(a1, "a"); letter(a2, "b")
    fig.savefig(out / "fig_A_frozen_think_now_vs_earlier.png"); plt.close(fig)


def figure_b(agg, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.4), gridspec_kw=dict(wspace=0.4))
    paired_bars(a1, agg, "live", "goal", 100)
    a1.set_ylabel("Games crossed (%)"); a1.set_ylim(0, 108); a1.set_title("More games crossed", pad=12)
    paired_bars(a2, agg, "live", "crashes")
    a2.set_ylabel("Crashes per game"); a2.set_title("Far fewer crashes", pad=12); a2.legend(loc="upper right")
    letter(a1, "a"); letter(a2, "b")
    fig.savefig(out / "fig_B_live_games_think_now_vs_earlier.png"); plt.close(fig)


def figure_c(agg, out):
    fig, ax = plt.subplots(figsize=(13.33, 7.0))
    y, height = np.arange(len(CONDITIONS))[::-1], 0.36
    for offset, speed, colour, label in [(height / 2, 1000, "#2a6fdb", "medium speed"),
                                         (-height / 2, 250, "#e07b39", "fast speed")]:
        mean, low, high = np.array([agg["live"][f"{c}|{speed}"]["goal"] for c, _ in CONDITIONS], float).T * 100
        ax.barh(y + offset, mean, height, color=colour, label=label)
        ax.errorbar(mean, y + offset, xerr=[mean - low, high - mean], fmt="none", ecolor="k", lw=1.2, capsize=3)
    ax.set_yticks(y, [label for _, label in CONDITIONS]); ax.set_xlim(0, 110); ax.set_xlabel("Games crossed (%)")
    ax.set_title("Full games: every approach, both speeds", pad=12); ax.legend(loc="lower right")
    fig.savefig(out / "fig_C_all_conditions_live.png"); plt.close(fig)


def efficiency_figure(result, out):
    """Compare compute per game for the same 12 starts in each configuration."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.85), sharey=True, layout="constrained")
    settings = result["live"]
    y = np.arange(len(settings))[::-1]
    labels = [f"{'Medium' if s['speed'] == 1000 else 'Fast'}, {s['budget'] // 1000}k" for s in settings]
    for ax, metric, divisor, label in zip(
        axes, ("requests", "tokens"), (1, 1000), ("Inference requests per game", "Generated tokens per game (thousands)")
    ):
        for key, label_arm, color, marker, offset in (
            ("fixed_budget", "Think Now", "#555B66", "o", 0.12),
            ("anticipatory", "Think Earlier", "#007C83", "s", -0.12),
        ):
            mean, low, high = np.array([
                [s["metrics"][metric][key][stat] for stat in ("mean", "low", "high")]
                for s in settings
            ]).T / divisor
            ax.hlines(y + offset, low, high, color=color, lw=1.2)
            ax.scatter(mean, y + offset, s=22, marker=marker, color=color, label=label_arm, zorder=3)
        ax.set_xlabel(label, fontsize=9)
        ax.set_xlim(left=-1)
        ax.set_ylim(-0.55, len(y) - 0.45)
        ax.grid(axis="x", color="#E5E7EB")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=9)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, labels)
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(out / "fig_game_efficiency.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--agg", type=Path)
    source.add_argument("--game-robustness", type=Path, help="supplemental game_robustness.json")
    parser.add_argument("--out", default=Path("anticipate/figures"), type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.game_robustness:
        efficiency_figure(json.loads(args.game_robustness.read_text(encoding="utf-8")), args.out)
        print(f"wrote efficiency figure to {args.out}")
        return
    agg = json.loads(args.agg.read_text())
    style()
    figure_a(agg, args.out); figure_b(agg, args.out); figure_c(agg, args.out)
    print(f"wrote 3 figures to {args.out}")


if __name__ == "__main__":
    main()

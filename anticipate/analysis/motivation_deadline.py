# Compare reasoning token counts with the latest useful time to deviate from Up under simulator
# search.
# Run python -m anticipate.analysis.motivation_deadline --out PATH. Uses saved age-study calls and
# snapshots, the pinned simulator, and Matplotlib.
# Added regression coverage: anticipate/tests/test_reporting.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75).

"""Motivation: does the model think longer when it has less time, and does the answer arrive in time?

For each saved age-study board, "deadline" = how many more turns the player can keep pressing Up
(the no-thinking model's answer on every board) and still reach the best 6-turn score, found by
exhaustive simulator search (crash = -10). "6+" means Up stays optimal for the whole horizon.
Joined with the thinking-on call's token count, this gives median thinking tokens by deadline and the
share of boards where the thinking answer (delay = floor(tokens / tokens-per-turn)) lands no later
than the deadline. Timing only: whether the answer is right is not counted.

Usage (CPU only, about 4 minutes):
  python -m anticipate.analysis.motivation_deadline --out anticipate/figures
"""
import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from age_study.common import make_env, player_y  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "age_study" / "data"
HORIZON, PENALTY = 6, 10
SPEEDS = {4000: ("slow (4000/turn)", "#2a9d8f"), 1000: ("medium (1000)", "#e9a23b"), 250: ("fast (250)", "#c8553d")}


def best_value(env, depth):
    if depth == 0 or env.terminal:
        return player_y(env)
    best = -10 ** 6
    for action in "USD":
        old_y = player_y(env)
        child = copy.deepcopy(env)
        _, done, _, collided = child.step(action)
        if done and action == "U" and old_y == 8:
            return 9 - PENALTY * int(collided)
        best = max(best, best_value(child, depth - 1) - PENALTY * int(collided))
    return best


def up_then_optimal(env, d):
    """Value of pressing Up d times, then playing optimally for the remaining horizon."""
    env, penalty = copy.deepcopy(env), 0
    for _ in range(d):
        if env.terminal:
            return player_y(env) - penalty
        old_y = player_y(env)
        _, done, _, collided = env.step("U")
        penalty += PENALTY * int(collided)
        if done and old_y == 8:
            return 9 - penalty
    return best_value(env, HORIZON - d) - penalty


def deadlines():
    snaps = [json.loads(l) for l in open(DATA / "snapshots.jsonl")]
    rows = []
    for i, s in enumerate(snaps):
        env, _ = make_env(s["difficulty"], s["seed"], s["prefix"])
        best, deadline = up_then_optimal(env, 0), HORIZON
        for d in range(1, HORIZON + 1):
            if up_then_optimal(env, d) < best:
                deadline = d - 1
                break
        rows.append(dict(id=f"{s['difficulty']}-s{s['seed']}-t{s['turn']}-{i}", deadline=deadline))
    return pd.DataFrame(rows).set_index("id")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=Path("anticipate/figures"), type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frame = deadlines()
    calls = [json.loads(l) for l in open(DATA / "calls.jsonl")]
    thinking = {c["id"]: c["completion_tokens"] for c in calls if c["mode"] == "deliberate" and c["rep"] == 0}
    frame["tokens"] = [thinking[i] for i in frame.index]
    frame["bin"] = pd.cut(frame.deadline, [-1, 0, 1, 2, 3, 5, 6], labels=["0", "1", "2", "3", "4–5", "6+"])
    for speed in SPEEDS:
        frame[f"intime_{speed}"] = frame.tokens // speed <= frame.deadline
    table = frame.groupby("bin", observed=True).agg(
        n=("deadline", "size"), med_tok=("tokens", "median"),
        q25=("tokens", lambda x: x.quantile(.25)), q75=("tokens", lambda x: x.quantile(.75)),
        **{f"intime_{s}": (f"intime_{s}", "mean") for s in SPEEDS})
    table.round(3).to_csv(args.out / "motivation_deadline_table.csv")
    print(table.round(2).to_string())
    print("Spearman(deadline, tokens):", spearmanr(frame.deadline, frame.tokens))

    plt.rcParams.update({"font.size": 20, "axes.titlesize": 24, "axes.labelsize": 20, "xtick.labelsize": 18,
                         "ytick.labelsize": 18, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight"})
    bins, x = list(table.index.astype(str)), range(len(table))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.6), gridspec_kw=dict(wspace=0.45))
    a1.errorbar(x, table.med_tok, yerr=[table.med_tok - table.q25, table.q75 - table.med_tok],
                fmt="o", ms=10, color="#3b5ba5", capsize=6, lw=2)
    for y, label in [(4000, "1 turn (slow)"), (1000, "1 turn (medium)")]:
        a1.axhline(y, color="0.6", ls="--", lw=1.2)
        a1.text(6.85, y + 80, label, ha="right", va="bottom", color="0.4", fontsize=18)
    a1.set_xticks(list(x), bins); a1.set_xlim(-0.4, 6.9); a1.set_ylim(0, 5800)
    a1.set_xlabel("Turns left before you must dodge"); a1.set_ylabel("Thinking tokens (median)")
    a1.set_title("Less time → more thinking", pad=14)
    for speed, (name, colour) in SPEEDS.items():
        values = 100 * table[f"intime_{speed}"].values
        a2.plot(list(x), values, "-o", color=colour, lw=2.5, ms=9)
        a2.text(len(table) - 1 + 0.2, values[-1] + {4000: 6, 1000: -6, 250: 0}[speed], name.split(" ")[0],
                color=colour, va="center", fontsize=18)
    a2.set_xticks(list(x), bins); a2.set_ylim(-4, 108); a2.set_xlim(-0.4, 6.6)
    a2.set_xlabel("Turns left before you must dodge"); a2.set_ylabel("Answer arrives in time (%)")
    a2.set_title("…so answers come too late", pad=14)
    for ax, text in ((a1, "a"), (a2, "b")):
        ax.text(-0.2, 1.04, text, transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom")
    fig.savefig(args.out / "fig0_motivation_deadline.png"); plt.close(fig)
    print(f"wrote {args.out}/fig0_motivation_deadline.png")


if __name__ == "__main__":
    main()

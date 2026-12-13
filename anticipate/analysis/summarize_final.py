# Build per-condition and paired estimates from completed timing cases while keeping frozen and
# live outcomes distinct.
# Run python -m anticipate.analysis.summarize_final --results final.jsonl --out PATH. Writes a
# per-case CSV and bootstrapped aggregate JSON.
# Added regression coverage: anticipate/tests/test_reporting.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75).

"""Summarize the final Think Now vs. Think Earlier run.

Reads the run's final.jsonl (one record per case) and writes:
  final_cases.csv  one row per finished case
  final_agg.json   per-condition means with 95% bootstrap intervals, and paired
                   differences (anticipatory minus fixed_budget at the same speed and budget)

Usage:
  python -m anticipate.analysis.summarize_final --results final.jsonl --out anticipate/results/final
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETED = ("fixed_budget", "anticipatory")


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
        config, score = record["config"], record["score"]
        rows.append(dict(
            mode=config["mode"], cond=config["condition"],
            B=config["B"] if config["condition"] in BUDGETED else None,
            speed=config["speed"], game=f"{config['difficulty']}{config['seed']}",
            snap=config.get("snapshot"),
            tokens=sum(turn["tokens"] for turn in record["rows"]),
            calls=sum(turn["model_calls"] for turn in record["rows"]),
            **score,
        ))
    frame = pd.DataFrame(rows)
    frame["label"] = frame.apply(lambda r: r.cond if pd.isna(r.B) else f"{r.cond}_{int(r.B)}", axis=1)
    return frame


def bootstrap(values, rng, n=2000):
    """[mean, 2.5th, 97.5th percentile] of the bootstrap distribution of the mean."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return [None, None, None]
    means = rng.choice(values, (n, len(values))).mean(1)
    return [round(values.mean(), 3), round(np.percentile(means, 2.5), 3), round(np.percentile(means, 97.5), 3)]


def summarize(frame, seed=0):
    rng = np.random.default_rng(seed)
    out = {"n_cases": len(frame)}
    frozen, live = frame[frame["mode"] == "frozen"], frame[frame["mode"] == "live"]
    out["frozen"] = {
        f"{label}|{speed}": dict(n=len(g), gain=bootstrap(g.height_gained, rng),
                                 crashes=bootstrap(g.crashes, rng), tokens=round(g.tokens.mean()))
        for (label, speed), g in frozen.groupby(["label", "speed"])}
    out["live"] = {
        f"{label}|{speed}": dict(n=len(g), goal=bootstrap(g.reached_goal.astype(float), rng),
                                 crashes=bootstrap(g.crashes, rng), maxh=bootstrap(g.max_height, rng),
                                 ttg=bootstrap(g.turns_to_goal, rng), tokens=round(g.tokens.mean()))
        for (label, speed), g in live.groupby(["label", "speed"])}
    pairs = {}
    for speed in (1000, 250):
        for budget in (1000, 2000):
            for mode, column in (("frozen", "height_gained"), ("frozen", "crashes"),
                                 ("live", "crashes"), ("live", "max_height")):
                key = "snap" if mode == "frozen" else "game"
                sel = (frame["mode"] == mode) & (frame.speed == speed)
                early = frame[sel & (frame.label == f"anticipatory_{budget}")].set_index(key)[column]
                now = frame[sel & (frame.label == f"fixed_budget_{budget}")].set_index(key)[column]
                diff = early.sub(now).dropna()
                pairs[f"{mode}|{column}|{speed}|{budget}"] = dict(n=len(diff), diff=bootstrap(diff, rng))
    out["paired_antic_minus_fixed"] = pairs
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--game-robustness", action="store_true",
                        help="audit the archival grid and write supplemental results to a new directory")
    args = parser.parse_args()
    if args.game_robustness:
        from anticipate.analysis.game_robustness import analyze, latex_table, load_audited

        if args.out is None:
            parser.error("--game-robustness needs an explicit new --out directory")
        result = analyze(load_audited(args.results))
        with args.results.open("rb") as source:
            result["input_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "game_robustness.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (args.out / "paired_games.tex").write_text(latex_table(result), encoding="utf-8", newline="\n")
        print(f"Audited {result['audit']['records']} cases; wrote paired game estimates to {args.out}")
        return
    if args.out is None:
        args.out = Path("anticipate/results/final")
    args.out.mkdir(parents=True, exist_ok=True)
    frame = load(args.results)
    frame.to_csv(args.out / "final_cases.csv", index=False)
    summary = summarize(frame)
    (args.out / "final_agg.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['n_cases']} finished cases -> {args.out}/final_agg.json, final_cases.csv")


if __name__ == "__main__":
    main()

"""No-model control: Think Earlier's trigger, timing and cache with a fixed all-D plan.

FakeModel answers every planning request with "Plan: D D ... D" at a cost of
B+8 tokens, so running the anticipatory condition with it is a scripted policy
on the real simulator: when the forecaster sees a trap, step down for the
planned turns, otherwise follow the default rule. No language model is called,
so these are not model results; they show how much the model's plan adds over
a fixed retreat.

Writes one CSV row per case: the ablation's 12 live games (speed 1000, B=1000)
and the final study's 100 frozen trap states (speeds 1000 and 250, B=1000).

Usage: python -m anticipate.analysis.scripted_retreat --out anticipate/results/ablation/scripted_retreat.csv
"""
import argparse
import csv
from pathlib import Path

from anticipate.conditions import FakeModel
from anticipate.run_experiment import ablation_cases, cases, _run_case


def rows():
    model = FakeModel()
    grid = list(ablation_cases(backend="fake", variant="C", arms=["anticipatory"]))
    grid += [case for case in cases(final=True, backend="fake", variants=["C"])
             if case[0]["mode"] == "frozen" and case[0]["condition"] == "anticipatory" and case[0]["B"] == 1000]
    for config, condition, start in grid:
        record = _run_case("scripted", config, condition, start, model)
        score = record.get("score") or {}
        yield dict(mode=config["mode"], game=f"{config['difficulty']}{config['seed']}",
                   snapshot=config["snapshot"], speed=config["speed"], status=record["status"],
                   crossed=score.get("reached_goal"), height_gained=score.get("height_gained"),
                   crashes=score.get("crashes"),
                   plan_requests=sum(row["job"] is not None for row in record["rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("anticipate/results/ablation/scripted_retreat.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = list(rows())
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    live = [r for r in data if r["mode"] == "live"]
    print(f"live: {sum(bool(r['crossed']) for r in live)}/{len(live)} crossed, "
          f"{sum(r['crashes'] for r in live)} crashes")
    for speed in (1000, 250):
        frozen = [r for r in data if r["mode"] == "frozen" and r["speed"] == speed]
        print(f"frozen speed {speed}: n={len(frozen)} mean gain "
              f"{sum(r['height_gained'] for r in frozen) / len(frozen):.2f}, "
              f"mean crashes {sum(r['crashes'] for r in frozen) / len(frozen):.2f}")


if __name__ == "__main__":
    main()

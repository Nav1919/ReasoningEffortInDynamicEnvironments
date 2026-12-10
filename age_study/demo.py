# Explain the observation-age experiment by tracing one saved decision through both reasoning
# modes and replay conditions.
# Use python -m age_study.demo --help. Reads saved observations and replies, then prints the
# action outcomes and costs without inference.
# No direct tests. Phase 2D testing gap: selection and missing-data CLI behavior.

"""Presentation demo: one decision, shown end to end (input -> both modes -> outcome).

    python -m age_study.demo --data age_study/data              # auto-pick a telling example
    python -m age_study.demo --data age_study/data --id E-s5-t12-301

Prints the board the model saw, the fast and deliberate answers (with token
counts and a reasoning excerpt), and what each answer leads to at every
update rate and observation age.
"""
import argparse
import json
from pathlib import Path

from age_study.common import AGES, RATE_NAMES, RATES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="age_study/data")
    ap.add_argument("--id", default=None)
    args = ap.parse_args()
    d = Path(args.data)
    snaps = {json.loads(l)["id"]: json.loads(l) for l in open(d / "snapshots.jsonl")}
    calls = {}
    for l in open(d / "calls.jsonl"):
        c = json.loads(l)
        if c["rep"] == 0:
            calls.setdefault(c["id"], {})[c["mode"]] = c
    scored = {}
    for l in open(d / "scored.jsonl"):
        r = json.loads(l)
        scored.setdefault(r["id"], {})[(r["rate"], r["age"])] = r

    sid = args.id
    if sid is None:   # a test-split case where deliberate wins slow but loses fast
        for i, g in scored.items():
            if snaps[i]["split"] != "test":
                continue
            slow, fast = g[(RATES[0], 0)], g[(RATES[-1], 0)]
            if (slow["cands"]["deliberate"]["utility"] > slow["cands"]["fast"]["utility"]
                    and fast["cands"]["deliberate"]["utility"] < fast["cands"]["fast"]["utility"]):
                sid = i
                break
        sid = sid or next(iter(scored))
    s, c = snaps[sid], calls[sid]
    print(f"=== Decision {sid}  ({'Easy' if s['difficulty']=='E' else 'Hard'} Freeway, "
          f"env seed {s['seed']}, turn {s['turn']}, player at y={s['y']})\n")
    print("INPUT: board the model sees (top row = goal y=9, P = player)")
    print(s["observation"]["state_string"])
    for mode in ("fast", "deliberate"):
        x = c[mode]
        print(f"--- {mode.upper()}: answer {x['executed_action']}  "
              f"({x.get('completion_tokens')} tokens, {x.get('latency_s', 0):.1f}s on GPU)")
        if x.get("reasoning"):
            r = x["reasoning"].strip().replace("\n", " ")
            print(f"    reasoning excerpt: {r[:300]} ... {r[-200:]}")
    print("\nOUTPUT: lanes gained by the common end turn (collision -> back to y=0)")
    print(f"{'world':>8} {'age':>4} {'delib delay':>12} {'fast':>6} {'delib':>6}  stale?")
    for rate in RATES:
        for age in AGES:
            r = scored[sid][(rate, age)]["cands"]
            print(f"{RATE_NAMES[rate]:>8} {age:>4} {r['deliberate']['delay']:>9} t "
                  f"{r['fast']['utility']:>6} {r['deliberate']['utility']:>6}  "
                  f"{'yes' if r['deliberate']['stale'] else ''}")


if __name__ == "__main__":
    main()

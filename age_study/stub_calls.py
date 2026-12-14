# Generate explicitly synthetic call records for testing the observation-age pipeline without an
# inference service.
# Use python -m age_study.stub_calls --help. Reads saved snapshots and writes synthetic call and
# interrupt JSONL to a separate directory.
# No direct tests. Phase 2D testing gap: deterministic generation and propagation of the synthetic
# marker.

"""SYNTHETIC model outputs for pipeline testing ONLY. Never report these numbers.

Fast = right 55% of the time; deliberate = right 85% (judged at the observed
state); deliberate tokens ~ lognormal around 1500. Writes calls.jsonl and
interrupts.jsonl into a separate stub folder.

    python -m age_study.stub_calls --snapshots age_study/data/snapshots.jsonl --out age_study/data_stub
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from age_study.common import INTERRUPT_CUTS, greedy_safe_action, make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", default="age_study/data/snapshots.jsonl")
    ap.add_argument("--out", default="age_study/data_stub")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.snapshots, out / "snapshots.jsonl")
    rng = random.Random(0)
    with open(out / "calls.jsonl", "w") as fc, open(out / "interrupts.jsonl", "w") as fi:
        for line in open(args.snapshots):
            s = json.loads(line)
            env, _ = make_env(s["difficulty"], s["seed"], s["prefix"])
            good = greedy_safe_action(env)
            n = int(rng.lognormvariate(7.2, 0.5))
            for rep in (0, 1) if rng.random() < 0.1 else (0,):
                for mode, p, tok in (("fast", 0.55, 2), ("deliberate", 0.85, n)):
                    a = good if rng.random() < p else rng.choice("UDS")
                    fc.write(json.dumps(dict(key=f"{s['id']}|{mode}|{rep}", id=s["id"], mode=mode,
                                             rep=rep, action=a, executed_action=a, fallback=False,
                                             completion_tokens=tok, reasoning_tokens=tok,
                                             latency_s=tok / 60, synthetic=True)) + "\n")
            for cut in INTERRUPT_CUTS:
                if cut < n:
                    p = 0.55 + 0.30 * cut / n
                    a = good if rng.random() < p else rng.choice("UDS")
                    fi.write(json.dumps(dict(key=f"{s['id']}|cut{cut}", id=s["id"], cut=cut,
                                             action=a, executed_action=a, synthetic=True)) + "\n")
    print("SYNTHETIC stub written to", out)


if __name__ == "__main__":
    main()

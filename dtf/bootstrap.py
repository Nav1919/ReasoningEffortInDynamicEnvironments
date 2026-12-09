"""Bootstrap paired stage-score deltas. Import paired_interval(before, after).
Inputs: before/after scores keyed by validation-board ID. Output: a 90% percentile interval.
"""
from random import Random
from statistics import mean

RESAMPLES = 2_000
SEED = 0
LEVEL = 0.90


def paired_interval(before, after):
    if before.keys() != after.keys() or not before:
        return None
    changes = [after[key] - before[key] for key in sorted(before)]
    rng = Random(SEED)
    draws = sorted(mean(rng.choices(changes, k=len(changes))) for _ in range(RESAMPLES))

    def percentile(fraction):
        index = fraction * (len(draws) - 1)
        low = int(index)
        return draws[low] + (index - low) * (draws[low + 1] - draws[low])

    return dict(lower=percentile(0.05), upper=percentile(0.95), level=LEVEL,
                resamples=RESAMPLES, seed=SEED, paired_boards=len(changes))

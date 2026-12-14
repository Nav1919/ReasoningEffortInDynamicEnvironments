# Measure whether a repair improves the diagnosed stage on matched boards.
# Use the same sorted board IDs for both outcomes and a fixed resampling seed.
# Tests: dtf/tests/test_dtf.py exercises the repair gate indirectly
# (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Added regression coverage: dtf/tests/test_contracts.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/74).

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
    # Resample paired differences so each draw keeps the two outcomes aligned.
    changes = [after[key] - before[key] for key in sorted(before)]
    rng = Random(SEED)
    draws = sorted(mean(rng.choices(changes, k=len(changes))) for _ in range(RESAMPLES))

    def percentile(fraction):
        index = fraction * (len(draws) - 1)
        low = int(index)
        return draws[low] + (index - low) * (draws[low + 1] - draws[low])

    return dict(lower=percentile(0.05), upper=percentile(0.95), level=LEVEL,
                resamples=RESAMPLES, seed=SEED, paired_boards=len(changes))

# Frozen held-out result — partial-observation Freeway

The policy was calibrated on development seeds 0–3, carried unchanged through
validation seed 4, and then evaluated once on seeds 5–7. This is a matched
single-decision counterfactual, not a live full-game or independent-agent
benchmark. Thirty-three physical states were selected by the frozen sampling
recipe (10/11/12 by seed; 12 advance, 12 wait, 9 retreat). All 132 GPT requests
completed; Qwen was queried on 21 complex slow-clock cases, selecting medium
18 times and low 3 times. No post-test refitting took place.

| Policy | Fresh safe at 1s / 4s | Fast utility | Fast collisions | Slow utility | Slow collisions | Medium calls at either clock |
|---|---:|---:|---:|---:|---:|---:|
| No memory / low | 29 / 29 | 25 | 22 | 16 | 14 | 0 |
| No memory / medium | 29 / 29 | 14 | 22 | 20 | 14 | 33 |
| History / low | 27 / 27 | 38 | 21 | 23 | 14 | 0 |
| History / medium | 31 / 31 | 41 | 19 | 26 | 11 | 33 |
| Clock only | 29 / 31 | 14 | 22 | 26 | 11 | 33 |
| Clock + state | 30 / 31 | 24 | 21 | 26 | 11 | 21 |
| Clock + Qwen | 30 / 29 | 24 | 21 | 28 | 12 | 21 / 18 |

Utility is summed over the 33 cases with a common simulator-reference
continuation per case/clock; collisions include waiting and continuation.
The clocks use measured inference elapsed time. These scores should not be
interpreted as crossings or statistically independent measurements.

**Result:** the frozen adaptive policy reduced medium allocations by 36% and
improved fast utility versus clock-only (24 vs 14) while matching slow utility
(26). It nevertheless underperformed the strongest fixed history/medium
baseline at the fast setting (24 vs 41). Qwen added 0.46 seconds in mean slow
decision time and gave a small utility increase (28 vs 26) with more
collisions and lower fresh safety. No broad adaptive or Qwen superiority is
established. Seed-level results vary substantially; only three independent
environment seeds are represented.

Offline verification reconstructed 132 actor requests, 66 routing records,
all fresh safety labels, and all 462 policy scores (66 matched case/clock
rows). Estimated standard inference cost for the batch: $0.022 excluding
cache adjustments; all consumption remains inside the aggregate authorized
budget. Preserve the frozen policy, protocol, attempts and replay JSON files.

![Held-out comparison](heldout-comparison.png)

Next: prepare a research synthesis and separately freeze a closed-loop
evaluation protocol before any additional held-out collection. Do not tune the
policy on these outcomes or claim the snapshot replay establishes game wins.

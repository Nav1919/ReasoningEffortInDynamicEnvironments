# Actor–advisor: archived 30-episode sweep

This is the saved `baselines_8b_run01` sweep collected December 5, 2026, copied
from previously ignored local files. `manifest.json`, `summary.csv` and all 30
compressed trajectories are byte-identical to those local originals. The
manifest contains original generation settings, model digests, prompt/source
hashes and attempted cells. It is historical evidence, not a fresh experiment.

Both roles used the recorded Qwen3-8B digest; the actor had thinking disabled.
There is one episode for each of six reveal rates and five development maps.
Selectors 0–4 correspond to simulator seeds 1000, 1001, 1002, 1003 and 1013.
Model seed is 0; temperature is 0.6. Advice is generated once then revealed in
cumulative whitespace-word chunks. The actor sees fresh state on every move;
the advice describes an increasingly old snapshot. This is a discrete reveal
clock: inference wall time does not advance the simulator.

| New words/turn | Finished episodes | Crossed | Completion rate | Mean reward | Mean crashes | Total crashes |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 5/5 | 1/5 | 20% | 6.8 | 62.4 | 312 |
| 16 | 5/5 | 0/5 | 0% | 0.0 | 70.2 | 351 |
| 32 | 5/5 | 1/5 | 20% | 13.6 | 50.2 | 251 |
| 64 | 5/5 | 3/5 | 60% | 38.6 | 25.4 | 127 |
| 128 | 5/5 | 3/5 | 60% | 29.6 | 28.2 | 141 |
| 256 | 5/5 | 3/5 | 60% | 30.6 | 24.4 | 122 |

“Finished” includes timeouts; completion rate means successful crossing.
Reward is `100 - turns` for a finished episode, with timeout `turns=100`.
The means include all five maps, not only crossings. Crashes are saved collision
flags checked against simulator replay. No significance or generalization claim
is made from one stochastic episode per cell on development starts.

## Reproduce without inference

From the repository root, after the standard installation:

```sh
python -m train_efficient_reasoning.analysis.actor_advisor --output-dir /tmp/actor-advisor-analysis
python -m decision_model_experiments.replay train_efficient_reasoning/evidence/actor_advisor_30/trajectories/seed_1_tp_64.json.gz --verify-only
```

The analysis rejects missing/duplicate cells, incomplete episodes, configuration
mismatches, damaged simulator replay, or any discrepancy with the published
`figures/baselines_8b_run01/plot_data.json` rows. `analysis/analysis.json` records
input SHA-256 hashes. `SHA256SUMS` covers this archive, analysis and validation
files; verify it from this directory with `shasum -a 256 -c SHA256SUMS`.
To regenerate the original baseline and reward-formula figures, use
`python -m train_efficient_reasoning.create_plots --log-dir train_efficient_reasoning/evidence/actor_advisor_30 --output-dir /tmp/actor-advisor-original-plots`.

## Figure selection and interpretation

![Two saved trajectories](analysis/advice_over_time.png)

The selection rule takes the lowest map selector crossing at 64 words/turn and
timing out at 8: map 1, simulator seed 1001. At 8 words/turn it timed out at 100
turns with 87 crashes; at 64 it crossed at turn 21 with 10 crashes. Both initially
repeated U into collisions. In the 64-word example the actor first stayed at
turn 11; in the 8-word example it first stayed at turn 87. Prefix length and
advice-board age show how a trace can remain in use long after its generating
observation. New advice resets both. The figure shows association between
available text and decisions, not the effect of changing the rate on identical
model responses. Responses differ, and the x-axis lengths differ.

- `analysis/by_reveal_rate.csv`: the six-row table.
- `analysis/trace_values.csv`: exact per-turn figure values.
- `analysis/analysis.json`: hashes, successful checks, and example selection.
- `generation_source/`: six recovered, byte-matching historical module snapshots.
- `validation/`: exact offline test output, CLI checks and branch inventory.
- [Single-episode demonstrations](../../../decision_model_experiments/evidence/illustrations/README.md)
  are separate evidence and never included in the table.

[Audit and limitations](../../../docs/actor-advisor-validation.md).

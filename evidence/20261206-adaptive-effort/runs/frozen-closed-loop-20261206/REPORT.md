# Supplemental closed-loop evaluation: frozen timing-aware Freeway policy

The original calibrated mapping was unchanged from the held-out snapshot
study. This supplementary evaluation reused benchmark test seeds 5 and 6;
it is not a second independent held-out split. Each seed was evaluated at
1 and 4 seconds per game turn, with three policies (12 episodes). The pinned
simulator's 100-turn limit was used rather than an artificially short call
cap. Model inference time advanced the logical world with S while waiting.

## Results

| Clock | Policy | Goal success | Collisions | Turns | GPT requests | Medium requests |
|---|---|---:|---:|---:|---:|---:|
| 1s | History / medium | 0/2 | 19 | 200 | 70 | 70 |
| 1s | Clock + state | 0/2 | 27 | 200 | 90 | 28 |
| 1s | Clock + Qwen | 0/2 | 28 | 200 | 90 | 30 |
| 4s | History / medium | 0/2 | 26 | 200 | 183 | 183 |
| 4s | Clock + state | 0/2 | 26 | 200 | 188 | 52 |
| 4s | Clock + Qwen | 0/2 | 22 | 146 | 130 | 23 |

Eleven episodes reached 100 turns. One slow Qwen episode stopped at turn 46
after an invalid model response; its lower collision count therefore does not
establish better safety. Neither adaptive policy achieved a crossing. The
deterministic controller reduced medium requests from 253 to 80 across both
clocks, but made more total requests (278 versus 253). Medium request count is
a proxy for allocated effort, not measured dollar savings by itself. The fast
Qwen configuration mechanically equals clock + state with independent model
sampling because its gate never invokes Qwen at the fast clock.

The model-free robust belief planner crossed seed 5 in 19 turns with no
collision and timed out on seed 6 without a collision. The risk-sensitive
local planner timed out on both seeds, with 12 collisions per episode.

## Diagnosis and verification

The transcript was independently replayed under the same pinned simulator:
1,146 game transitions matched exactly, 751 GPT requests and 35 Qwen requests
were reconstructed from public observation history and the frozen router, and
the policy hash matched. Of the 148 recorded collisions, 68 occurred during
inference waiting and 80 occurred during an applied model action. At 121 of
the collision states, every legal immediate action would have collided; this
is an evaluation-only counterfactual, not evidence that those states were
unavoidable earlier in the trajectory. It supports investigating multi-turn
viability under uncertainty as well as latency.

The batch took approximately 27 minutes across the two separately bounded
seed batches. Estimated standard inference expense was $0.122 before cache
adjustments. Conservative cumulative accounting was $1.160 of the authorized
$2 cap. No model or policy changed after the test began.

## Research conclusion

The held-out single-decision adaptive policy was less expensive in medium
allocations but did not consistently defeat the strongest fixed baseline.
The closed-loop extension provides no evidence of a game-completion benefit.
This negative result should be reported, rather than omitted or addressed by
retuning on test seeds. A future study may separately preregister trajectory
planning, stronger belief dynamics and lookahead under partial observability.

Artifacts: `protocol.json`, `summary.json`, `verification.json`,
`local-baselines.json`, and 12 episode JSONL journals.

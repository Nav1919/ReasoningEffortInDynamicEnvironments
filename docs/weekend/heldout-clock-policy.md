# Frozen held-out comparison: partial-observation Freeway

Hypothesis: a timing- and complexity-conditioned choice of observation history
and GPT effort can remain competitive across world speeds with fewer medium
requests than always-medium. The local Qwen effort override may improve
decisions at some cost in latency. Negative or null outcomes are reported.

Policy: freeze the development-calibrated artifact already used for seed-4
validation; no refitting. At 1 s/turn, straightforward -> history/low,
complex -> memoryless/medium. At 4 s/turn, straightforward -> history/low,
complex -> history/medium. Complexity is the previously implemented public
risk estimate (advance risk > 0 or fractional risk on any immediate action).
Clock-only and four fixed memory/effort arms are controls. The Qwen override
is invoked only on complex slow cases and may change effort, not memory.

Test: hard Freeway, radius one, phase-masked observations, seeds 5, 6, 7 only.
For each seed, generate twelve deterministic public-policy/exploration
trajectories using the same recipe as validation (RNG seed 100*seed+i).
Deduplicate physical states, excluding no-safe-action and identical memory
inputs as before. Select up to four per advance/wait/retreat category per seed;
if a category has fewer eligible cases, retain all available and report counts.
One independent GPT request per fixed arm per snapshot, randomized arm order,
maximum 36 snapshots/144 paid calls. All four share the prior actor prompt,
GPT-6 Luna native low/medium and 2048 output-token limit. Qwen3:8b stays pinned,
thinking off, warmed once; router choices collected prior to actor outcomes.

Metrics: fresh safety and five-turn reference utility; logical timing replay
at 1 and 4 seconds per turn, holding S while waiting and using the same
simulator-reference continuation through a common horizon across policies.
Selected policies reuse the corresponding measured fixed-arm response, adding
measured Qwen routing latency. This measures a paired single-decision
counterfactual; not independent gameplay. Invalid/failed responses remain in
the fresh denominator; incomplete pairs are reported separately for timed
replay. Report totals, per-seed effects, latency, medium allocations, safety
and collisions. Treat seed as the cluster, not individual correlated rows;
three seeds are insufficient for strong population inference.

Budget: 20-minute runtime, no automatic retries, existing aggregate $2 ceiling;
check durable request receipts before collection. Stop after this one frozen
batch. No tuning or further held-out collection in response to the result.

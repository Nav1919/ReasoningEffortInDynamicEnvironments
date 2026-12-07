# Reasoning effort in dynamic Freeway environments — research synthesis

## Research question

When an agent receives incomplete observations while a changing world continues
to advance, when does additional reasoning or history improve decisions enough
to compensate for inference delay? Can a calibrated adaptive policy select
reasoning effort more efficiently than fixed-effort policies?

## Approach

We use pinned RealtimeGym Freeway with a development/validation/test seed
split (0–3 / 4 / 5–7). Fully observed Freeway has deterministic public traffic
physics. An explicit observation projection hides movement countdown phases
and optionally traffic beyond the player's local radius. The original
simulator is unmodified. The partial-observation belief state retains only
information inferred from observed positions and previous visible motion.

The actor is GPT-6 Luna with native low/medium reasoning settings. Qwen3:8B,
local and thinking-disabled, is the optional effort router. A deterministic
clock-and-complexity policy determines history use and effort; the Qwen
override is called only in slower complex conditions. Fixed model, fixed
outputs, public information, and exact response records are maintained within
comparisons. Early pilots and development explorations are not independent
confirmatory samples.

## Main findings

1. Fully observed Freeway is solvable without an LLM: a public-physics
   time-layer planner crossed all eight development difficulty/seed cases
   without collisions. A one-step greedy controller failed hard boards,
   demonstrating a planning horizon issue rather than an inherently
   unsolvable game.
2. Under phase masking and limited visibility, history improved a conservative
   planner. With radius one, both memoryless and history-aware planners crossed
   5/8 cases, but the latter had zero collisions versus 34 for memoryless,
   illustrating a safety–progress tension.
3. The four-arm development snapshot study (24 matched situations; 96 GPT
   requests) found history/medium safe in 24/24 fresh states, versus 21/24
   for history/low. Mean inference latency was 2.45s. With a 1s update clock,
   history/medium replay utility was -2, but with a 4s clock it was 30, the
   highest in that development batch. This motivates testing the interaction
   without assuming a universal superiority of medium effort.
4. The frozen timing-aware policy was tested on validation seed 4 (18 matched
   states), using medium on 11/18 decisions at either clock. Utility was 24
   at 1s vs 25 for the strongest fixed low-history control, and 56 at 4s,
   matching fixed history/medium. Qwen's additional latency did not improve
   those validation utility totals.
5. Final held-out snapshots on seeds 5–7 (33 matched states, 132 GPT requests)
   showed lower fast utility for the adaptive policy than fixed history/medium
   (24 vs 41), and equal slow utility (26 vs 26). Adaptive medium allocations
   were 21 instead of 33. The Qwen override achieved 28 slow utility with more
   collisions and lower fresh safety. Only three independent seeds are
   represented; no general adaptive superiority is established.
6. Supplemental closed-loop games on test seeds 5 and 6 (12 episodes) produced
   zero GPT crossings. Eleven ended at their 100-turn limit; one stopped due
   to an invalid reply. Of 148 collisions, 68 occurred during waiting and
   80 during applied actions. At 121 collision states all immediate moves
   would have collided. The robust local belief planner crossed one of the two
   seeds with zero collisions.

## Interpretation

The results support a distinction between immediate decision accuracy,
inference latency, and trajectory-level success. More reasoning and history
can improve fresh choices, but the effect is condition-dependent and did not
yield a robust gameplay improvement. A simple adaptive mechanism can save
medium allocations, yet its utility advantage over a strong fixed baseline
failed to generalize. Routing itself introduces a measurable overhead.

This is a defensible negative/mixed finding, not proof that adaptive reasoning
never helps. The observed accumulation of trap states motivates a future,
separately frozen study of multi-step viability and uncertainty. No further
optimization should use the already exposed held-out results as training data.

## Reproducibility and artifacts

- `gpt-multistep-planning-20261206/local-lookahead.json`
- `freeway-partial-observation-20261206/summary.json`
- `partial-snapshot-study-20261206/protocol.json`, `results.json`, `timed-replay.json`
- `clock-policy-validation-20261206/frozen-policy.json`, `timed-replay.json`
- `clock-policy-heldout-20261206/REPORT.md`, `heldout-comparison.png`
- `frozen-closed-loop-20261206/REPORT.md`, `summary.json`, `verification.json`

Pinned source, run manifests, raw API usage, original failed runs and replay
traces are retained. Logical clock replay holds the player still during
measured inference and uses an explicit simulator-reference continuation for
snapshot utility. This is not continuous real-time execution or full-policy
gameplay. Closed-loop results are separately recorded.

## Limitations and paper preparation

Small seed counts, selected categories, one response per fixed arm, provider
latency variability, and the simplified logical clock limit inference. Use
paired descriptive results and per-seed plots rather than treating snapshots
as independent trials or claiming statistical significance. The supplementary
game study reuses two test seeds and is not an additional independent split.
The project should reconcile this adaptive-effort line of work with the
repository's broader diagnose-then-fix research question before writing the
final submission. Human review of conclusions and protocol is required.

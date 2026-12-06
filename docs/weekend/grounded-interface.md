# Grounded-observation development repair

The initial local GPU pilot completed but both modes scored zero on development
starts 0 and 1. Quick mode repeatedly selected U and replayed the same collision
cycle. Its stateless prompt lacked recent failure feedback. Native deliberate
responses spent substantial time decoding the mixed cell/timer representation
and often arrived after many world updates. These observations motivate this
development repair; they do not establish a held-out result.

Hypothesis: lossless integer-cell observations plus past transition feedback can
remove representation ambiguity and expose reset loops without supplying an
action oracle. The model, native thinking controls, sampling, output ceiling,
simulator and one-second live clock stay explicit in the next frozen protocol.
Changing the interface is a new development condition; keep prior data intact.

`freeway_observation.decode` reconstructs current heads, occupied cells, movement
period and timer countdown from the public observation. It does not query the
simulator or predict future outcomes. `source_grounded` names the new prompt;
legacy prompts retain their wording. Every prompt includes at most eight actual
past transitions, restricted to the selected observation turn. A delayed view
cannot receive newer feedback through this path.

Before live comparisons, an optional explicitly frozen `static_checks` list
tests comprehension on development-only states. Each check uses the same setup
prefix and question in both modes, with the world paused during generation.
One-step counterfactual outcomes are computed AFTER the response solely for the
diagnostic report. They never enter the model payload. If a mode produces an
invalid answer or chooses an immediate collision when a noncollision alternative
exists, the live cells are retained as missing and the batch stops for review.
Static checks are not pooled with live policy performance or held-out evidence.

Dependencies: existing pinned simulator and model. Acceptance: decoder parity
against simulator cells/timers, no future-feedback leakage, replayable actions,
honest gate/failure/missing-cell evidence and existing regression suites. Native
thinking remains enabled in deliberate mode; do not hide latency with rescue
calls, forced actions, token truncation or a slower world chosen after results.

Artifacts: decoder/prompt, integration, diagnostic utility, tests, frozen protocol,
raw calls, static gate, native episodes and replay/freshness/comparison reports.
`audit_freeway_failures.py` is offline simulator-reference analysis, not an LLM policy.
It can verify a bounded reference crossing and distinguish fresh-action safety
from safety at the actual application tick. Its routes and labels are never
supplied to the experimental model.

Compute allowance: one local GPU development verification batch within the
remaining shared 1200-second reservation, zero paid inference. Development starts
only; validation/held-out starts remain untouched. Stop after the frozen gate
and bounded live batch, preserving negative results for human review. No merge.
Implementation and analysis assisted by Codex at the owner's request.

The first frozen grounded trial retained the one-letter output contract. Its
fresh-state check failed in quick mode (fatal U); native deliberate mode chose S.
The gate correctly skipped all live cells. Preserve that attempted repair.

The next opt-in condition, `response_contract: assess_then_act_v1`, asks the
model to generate three short arrays of predicted next-turn occupied cells and
then its action. Both native modes use the same schema and prompt. The model
computes those arrays; code supplies no future cells or action labels. The parser
checks structure and retains even an inconsistent action. The static diagnostic
also checks the model's collision predictions against post-call simulator
references. Live execution never replaces the model's choice using those
references. This tests whether explicit public computation helps a native
thinking-off model whose single-letter answers repeatedly failed the gate.
Record its extra generation time and tokens as policy cost.

The full-table assessment trial also failed quick-mode readiness: it copied
current cells from all lanes into each candidate prediction. Native deliberate
mode predicted the immediate collision correctly and chose S. Its roughly
two-minute response reinforces the live-clock limitation. No live cells ran.

The final development variant, `source_grounded_local`, groups current cars by
the U/S/D destination lanes and supplies two explicitly synthetic arithmetic
examples. It removes distant lanes from the model view. Future cells and the
action remain model-generated. Record this information restriction and teaching
condition separately from the full-view trials; it is not a controlled ablation
of feedback alone. The same fresh-state gate applies, with no further automatic
prompt attempts if readiness fails. All attempted protocols remain preserved.

The local-view trial also failed the quick-mode check. Deliberate selected the
safe S action but misclassified the D candidate. All three repairs therefore
retained the live cells as missing, with no additional prompt search. These are
observations on one selected development state, not a global model-capability
claim. A separate observation-only positive control crossed starts 0 and 1 in
13/11 turns with scores 87/89 and no collisions. Those are algorithmic control
results, not LLM performance; the experimental adapter does not use that policy.

`calibrate_freeway_clock.py` reuses the first grounded frozen-state calls with
the existing age-study rates/ages and evaluator. It reports a retrospective
development calibration, preserving raw-source hashes and native request
controls. On the selected fresh state the deliberate action gains two lanes at
4000 tokens per turn; its advantage reverses with age or faster updates. This
single-state illustration is not a new held-out result. It uses a common
simulator-reference continuation and is not an online whole-policy episode.
The grounded prompt also differs from the official actor prompt, so these data
must remain outside the official age-study dataset. The next research decision
is a separately approved pilot using the existing actor prompt and token-clock
grid, with all invalid and negative outcomes retained.

# Supplementary closed-loop evaluation

Freeze the exact held-out timing policy, without changing its mapping in
response to snapshot outcomes. Compare fixed history/medium, calibrated
clock+state, and the calibrated policy with its previously defined gated Qwen
effort override. Both use the same native GPT-6 Luna model and public
radius-one, phase-masked observation representation. Qwen3:8b remains pinned.

The official benchmark only supplies seeds 0–7, so this supplemental game
evaluation uses the first two numeric test seeds, 5 and 6. They were used in
the snapshot evaluation and do not constitute another independent held-out
set. Use both 1 and 4 seconds/turn and a matched start per policy. Two batches
of at most 20 minutes each, one seed per batch; natural game limit 100 turns,
at most 100 actor requests per episode. Report every missing or incomplete
condition; do not continue after a budget or runtime stop. No retries, no
policy changes after outcomes. No additional held-out snapshot collection.

At each decision update the public belief from actual observations, retaining
history across turns and resetting it at collisions. Select the frozen mode
using only the clock and the public risk feature; call the local router only
on slow complex cases, charging its measured elapsed time. Hold S for
floor(total measured inference seconds / seconds per turn), then execute the
literal model action. Each applied action consumes one turn. The simulator is
not run continuously during inference; control overhead and fractional time
are excluded, as in the prior logical clock. Invalid replies end an episode.

Record complete per-turn trajectories, all requests, crossings, collisions,
progress, tokens, actual reasoning allocation, elapsed latency and cost.
Include prior robust and risk-sensitive local policy definitions as separate
model-free reference runs on these same starts. Use the original aggregate $2
budget, reconciled from durable token receipts at conservative rates, and
reserve each paid request before dispatch. Halt on a missing usage record or
unexpected model/tier. No merging or publication.

# Development pilot: observation uncertainty in Freeway

Hypothesis: restricted observation introduces uncertainty that changes the
value of memory and planning. The deterministic fully observed benchmark is
preserved. This is a proposed extension of the research protocol, not adopted
held-out evidence.

Conditions: hide all countdown phases; optionally expose only traffic lanes
within two or one lane of the current player. Position, direction, speed and
length of visible cars remain available. IDs derive from public row order; no
hidden lane counts, encoded phase, ASCII board, private state or seed enter the
controller. Collision reset is public. All compared policies in a condition
receive the same projection.

Compare memoryless phase hypotheses and a history-aware belief over possible
positions and phases, with robust 24-turn search. Unknown lanes are treated as
blocked until seen; this is a conservative baseline, not a proof of optimality.
Forecasts are checked against the simulator after decisions, with no answer
keys passed back. Compare with the already evaluated fully observed baseline.

Use development seeds 0–3, both difficulties, maximum 100 turns per episode.
Record crossings, collisions, progress, observed belief ambiguity and prediction
coverage. Preserve every trace. Cost $0 and no paid inference, held-out runs,
new packages, or simulator changes. Stop after all 48 masked policy episodes.
Only consider a further model experiment once the observation condition is
shown to create a useful distinction; freeze the next protocol before doing so.

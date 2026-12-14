# Recovered historical source snapshots

These six files reproduce every `implementation_sha256` entry in the archived
manifest. Each was recovered from a committed file version, with matches
listed in [the source audit](../validation/generation-source-audit.json).
No single locally available Git commit matches all six manifest entries.
This directory is an assembled source record, not a claim that one commit
or a complete runnable environment produced the sweep. Exact prompts, raw
responses and settings remain in the trajectories. The tested replay and
analysis code is on the audit PR based on main; fresh inference is not claimed
to reproduce the historical stochastic episodes. Do not copy these files over
current code to resume the old batch.

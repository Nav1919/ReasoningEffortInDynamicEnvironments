# December 6 adaptive effort research evidence

Start with [research synthesis](research-synthesis.md), the [held-out report](runs/clock-policy-heldout-20261206/REPORT.md),
and the [closed-loop report](runs/frozen-closed-loop-20261206/REPORT.md).
The [held-out figure](runs/clock-policy-heldout-20261206/heldout-comparison.png)
shows the complete fixed and adaptive comparison. This evidence includes mixed
and negative findings, not just successful runs.

The `runs/` directory holds all 20 research run/analysis packages. `raw-local/`
contains earlier Qwen GPU, grounded readiness and token-clock request/episode
records. `verification/historical-tests/` records the earlier observed test
results. `manifest.json` maps every published scientific file back to its
original source checksum and documents compression/redactions. Operational
runtime dumps, private account material, VPS receipts, SQLite state, and
redundant Git bundles are excluded; the original private workspace backups
remain intact. The original scientific code commits are included in this
branch history. Agent assistance is disclosed in the commit messages.

These are selected development, validation and frozen held-out research
experiments, not an assertion that the adaptive method is superior. Seed 4
was validation; seeds 5–7 were the held-out snapshot comparison. The final
supplementary game study reused seeds 5 and 6 without refitting. Do not tune
on these results and label any future experiments separately.

Offline verification: [instructions and archived collectors](../../scripts/research_runs/README.md).

Final publication verification on the pinned Linux scientific image, with
network disabled and an ephemeral writable `/tmp`: **132 root unit tests**
and **170 separate tests** passed. Evidence replay verified 48 episodes,
2,810 game transitions and 906 snapshot policy scores. The first read-only
container check lacked a writable temporary directory and failed tests that
needed one; that attempt is retained in `verification/final-checks.json`,
and the complete passing rerun is in `verification/final-checks-tmpfs.json`.

Related literature: Wen et al.,
[Real-Time Reasoning Agents in Evolving Environments](https://arxiv.org/html/2511.04898v1)
(2025), Table 6 reports a normalized score of zero for DeepSeek-R1 reactive
on hard Freeway, while Appendix C.4 discusses efficient search for fully
observed Freeway. Our modified observation and timing conditions are not
an exact replication. See also Wang et al.,
[On the Planning Abilities of OpenAI's o1 Models](https://arxiv.org/html/2409.19924v4)
(2024), and Valmeekam et al.,
[PlanBench](https://arxiv.org/abs/2206.10498) (NeurIPS 2023), for evidence of
planning limitations in language models.

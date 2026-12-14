# Final report and reproducibility handoff

The repository contains a [report PDF](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/blob/ebbf135eb1b8c988ed8381c99b4e78fe584f4982/docs/report/main.pdf) and [LaTeX source](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/blob/ebbf135eb1b8c988ed8381c99b4e78fe584f4982/docs/report/main.tex)
on `ablation-anticipation` at [ebbf135eb1b8c988ed8381c99b4e78fe584f4982](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/commit/ebbf135eb1b8c988ed8381c99b4e78fe584f4982).
This page is the repository handoff, not the PDF. The submitted external copy
was not inspected or edited in this audit, as requested by the user.

Audit code branch: [codex/actor-advisor-submission-audit](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/codex/actor-advisor-submission-audit).
The exact reviewed commit is recorded in the PR and validation response.

## Code and evidence versions

| Deliverable | Exact location |
|---|---|
| Maintained code and offline verifier | [main at 3669d64](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/3669d64cd6f65f68660fc630de9c51e967a3f6d8) |
| Original anticipatory study branch | [anticipatory-reasoning at 7500e1a](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/7500e1a3d1fd2349d7b50f61b37750821fb4e1a2); it does not contain `train_efficient_reasoning/`, the final PDF, or `scripts/verify_offline.py` |
| Report and ablation evidence | [ablation-anticipation at ebbf135](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/ebbf135eb1b8c988ed8381c99b4e78fe584f4982), including [raw ablation logs](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/blob/ebbf135eb1b8c988ed8381c99b4e78fe584f4982/anticipate/results/ablation/ablation.jsonl) and [summary](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/blob/ebbf135eb1b8c988ed8381c99b4e78fe584f4982/anticipate/results/ablation/summary/ablation_summary.csv) |
| Actor–advisor raw sweep and regenerated table | [Archive and table](../train_efficient_reasoning/evidence/actor_advisor_30/README.md) on this PR branch |
| Offline validation and remaining gaps | [Audit](actor-advisor-validation.md), [exact test logs](../train_efficient_reasoning/evidence/actor_advisor_30/validation/) and [testing commands](testing.md) |
| Report-ready additions to Sections 4.5 and 6–8 | [Text below](#report-ready-text) |

The report/ablation branch is not a substitute for main: it lacks the frozen
actor–advisor implementation and current verifier. Main contains integrated
anticipatory core modules and later regression tests, but not the ablation
extensions, their results, `docs/anticipate.md`, or the report PDF. The 2,016-run
main-study raw file referenced by the branch's pod script is not published in
any of the three audited trees. Do not claim all report results can be rebuilt
from a main-only checkout. [Path inventory](../train_efficient_reasoning/evidence/actor_advisor_30/validation/branch-audit.json).

## Report-ready text

### Section 4.5: interpreting the reveal-rate sweep

Across the five development maps at each reveal rate, all 30 saved episodes
finished, but only 11 crossed. At 8, 16, 32, 64, 128 and 256 new advice words
per turn, crossing counts were 1, 0, 1, 3, 3 and 3 out of five; mean rewards
were 6.8, 0.0, 13.6, 38.6, 29.6 and 30.6. The best observed mean reward was
at 64 words, while 256 had slightly fewer crashes (24.4 versus 25.4 per game).
Thus performance did not improve monotonically with reveal rate. Smaller
chunks can leave the actor using incomplete advice about an increasingly old
board; larger chunks expose more text and exhaust a trace sooner, triggering
new advice. The actor still sees fresh state each turn, and model wall time
does not advance this discrete simulator. These descriptive results do not
establish 64 as an optimum or identify a causal mechanism. One stochastic
episode per map and rate provides no generalization or significance claim.
The Nimble and manually rewritten-trace demonstrations are separate,
reference-specific illustrations, excluded from these aggregates; the saved
Nimble example records Qwen3-4B advice, and the rewrites are conditioned on a
known successful trajectory.

### Section 6: repository structure

Use main at `3669d64cd6f65f68660fc630de9c51e967a3f6d8` for the maintained
`decision_model_experiments/` runner/replay, `train_efficient_reasoning/`
frozen baselines and offline analysis, and `scripts/verify_offline.py`.
The report, additional anticipatory ablation code and ablation evidence are
on `ablation-anticipation` at `ebbf135eb1b8c988ed8381c99b4e78fe584f4982`.
The older `anticipatory-reasoning` branch at `7500e1a3d1fd2349d7b50f61b37750821fb4e1a2`
contains the original anticipatory study but neither frozen actor–advisor
baselines nor the report PDF. These versions have different contents and test
commands; their evidence and counts must be identified by revision.

### Section 7: verified deliverables

The actor–advisor handoff includes a 30-episode manifest, exact saved prompts
and responses in replayable trajectories, per-rate crossing/reward/crash
aggregates, a two-episode explanatory figure with per-turn CSV values,
recovered historical source files matching the manifest hashes, and exact
offline test logs. Single-episode demonstrations and failed rewrite variants
are archived separately. Training remains a scaffold; no training run or
new live-model experiment was performed for this validation. The repository
PDF and ablation artifacts have explicit versioned links; the referenced
2,016-run main-study raw file remains absent from the audited Git trees.

### Section 8: testing and reproducibility

The main-based audit passed 411 offline tests across seven standard suites:
91 core, 171 decision-model, 24 observation-age, 21 worksheet, 51 anticipatory,
32 Diagnose-then-Fix and 21 frozen actor–advisor tests (including four added
analysis regressions). The 30 archived sweep trajectories and four separate
illustrative episodes replayed successfully, and regenerated sweep rows
exactly matched the previously published plotting data. Runner help entry
points, the replay CLI and original plot regeneration also passed. Validation
used macOS, Python 3.13.12, NumPy 2.5.3, pygame 2.6.1 and Matplotlib 3.11.2.
The historical seven-test smoke suite requires a separate Python 3.13.5 /
NumPy 2.2.6 runtime and was not rerun; no new coverage percentage was measured.
These checks validate implementation and saved evidence, not fresh stochastic
inference or model quality. Exact commands, output and limitations accompany
the evidence archive.

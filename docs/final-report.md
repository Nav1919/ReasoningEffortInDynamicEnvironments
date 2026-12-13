# Final Report

Read the [submission PDF](report/main.pdf) or inspect the [LaTeX and figures](report/).
From `docs/report/`, run `tectonic main.tex` or compile `main.tex` with
pdfLaTeX until the cross-references resolve. The project uses the figure files
and paired-results table in the same directory tree.

## Rubric map

| Requirement | Where to find it in the report |
| --- | --- |
| Background and Motivation | Section 1, including a literature review and the relationship to AgileThinker |
| Methods and Accomplishments | Section 2, including Freeway, baselines, the token clock, and the methods for each study |
| Results and Discussion | Section 3, including held-out comparisons, the ablations, the paired robustness analysis, and limitations. The appendices show inputs and per-setting results. |
| Changes to Goals | Section 4, including the scope change and training and comparisons left open |
| Project Structure | Section 5 and the [repository user guide](user-guide.md) |
| Deliverables | Section 6 and the linked inventory below |
| Testing and Validation | Section 7 and the [offline verification guide](testing.md) |

## Deliverables

- [Freeway quickstart and replay guide](user-guide.md) and [saved pilot evidence](../evidence/freeway_20261008/README.md).
- [Observation-age code, data and results](../age_study/), including saved model calls and a replay demo.
- [Diagnose-Then-Fix tools](../dtf/) and [study write-up](freeway_diagnosis.md).
- [Think Earlier and its controls](anticipate.md), [raw ablation logs](../anticipate/results/ablation/), and [original full-game archive and regeneration commands](game-robustness.md).
- [Paired game estimates](../anticipate/results/robustness/game_robustness.json) and [efficiency figure](report/figures/fig_game_efficiency.pdf).
- [Actor/advisor experiments](../decision_model_experiments/) and [frozen baselines](../train_efficient_reasoning/).
- [Offline test runner](../scripts/verify_offline.py), [source-to-test index](development/source-documentation.md), and [final presentation](https://www.canva.com/design/DAHdD35WrdI/hfNGkPw674-_fTQUditsqQ/edit).

The saved calls and logs support offline reanalysis. Repeating model generation
requires the model and runtime described in each study's runbook.

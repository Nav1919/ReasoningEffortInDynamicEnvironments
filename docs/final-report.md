# Final report and reproducibility handoff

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
- [Actor/advisor experiments](../decision_model_experiments/), [frozen baselines](../train_efficient_reasoning/), and the [30-episode sweep and regenerated analysis](../train_efficient_reasoning/evidence/actor_advisor_30/README.md). The [actor–advisor validation record](actor-advisor-validation.md) includes replay checks, illustrative episodes, and source provenance.
- [Offline test runner](../scripts/verify_offline.py), [source-to-test index](development/source-documentation.md), and [final presentation](https://www.canva.com/design/DAHdD35WrdI/hfNGkPw674-_fTQUditsqQ/edit).

The saved calls and logs support offline reanalysis. Repeating model generation
requires the model and runtime described in each study's runbook.

## Evidence provenance

The actor–advisor sweep covers five development maps at six advice reveal rates.
It crossed 11 of 30 games. The best observed mean reward was 38.6 at 64 words
per turn, with three crossings out of five. The sweep supports descriptive
comparisons across those runs. See the [validation record](actor-advisor-validation.md)
for the limits on generalization and the separate illustrative runs.

The [actor–advisor audit handoff at `acfb4bf`](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/blob/acfb4bf/docs/final-report.md)
records the historical branch inventory and test counts from PR #81.
This checkout includes its evidence alongside the final report and ablation
code. The 2,016 original study cases are available through the
[separate results archive](game-robustness.md#evidence-and-commands).
For this checkout's tests, see [submission verification](submission-validation.md).

# Reasoning Effort in Dynamic Environments

Does an AI agent make better decisions when it has more time to think, even
when the situation can change before it acts? This project studies that
tradeoff in Freeway, a seeded traffic simulator. The agent tries to cross a
road by moving up, moving down, or staying in place.

## Quickstart

From a terminal with Python **3.13.2** and Git installed:

```sh
git clone https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments.git
cd ReasoningEffortInDynamicEnvironments
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-freeway.txt
python replay_freeway.py evidence/freeway_20261008/live_01_seed0_tick2.json.gz
```

The last command should report **48 verified turns and 6 collisions**. It
replays a recorded game without contacting a model. The
[user guide](docs/user-guide.md) explains dependencies, safe output locations,
representative experiments, and common setup problems.

## Experiment map

| Study | Code and guide | Checks and recorded results |
|---|---|---|
| Freeway simulator and original timing runs | [Runner](run_model_freeway.py), [simulator interface](docs/freeway_interface.md) | [Replay tests](test_reproducibility.py), [October evidence](evidence/freeway_20261008/README.md) |
| Observable boards and scenario bank | [Renderers](freeway_observations.py), [scenario tool](freeway_scenarios.py), [Stage A guide](docs/stage-a.md) | [Renderer tests](test_freeway_observations.py), [scenario tests](test_freeway_scenarios.py) |
| Decision models and replay | [Runner](decision_model_experiments/experiment_runner.py), [replay guide](decision_model_experiments/replay.md) | [Runner tests](tests/test_experiment_runner.py), [saved token-pressure comparison](decision_model_experiments/hardcoded_reasoning_by_time_pressure.json) |
| Observation age and worksheets | [Study code](age_study/), [worksheet code](age_study/worksheet/), [study plan](age_study/PLAN.md) | [Study tests](age_study/tests/), [worksheet tests](age_study/worksheet/tests/), [saved analyses](age_study/results/) |
| CPU baselines | [Runner](age_study/cpu_baselines.py), [summary tool](age_study/cpu_baselines_summary.py) | [Regression tests](age_study/tests/test_cpu_evidence_regressions.py), [report and figures](results/final_baselines_cpu/report.md) |
| Anticipatory reasoning | [Timing experiment](anticipate/run_experiment.py), [walkthrough](anticipate/video/VIDEO_SCRIPT.md) | [Tests](anticipate/tests/), [saved planner checks](anticipate/results/) |
| Diagnose-then-Fix | [DTF code](dtf/), [runbook](dtf/RUNBOOK.md) | [Tests](dtf/tests/), [synthetic example outputs](dtf/examples/fake_run/) |
| Frozen actor/advisor baselines | [Runner and guide](train_efficient_reasoning/README.md) | [Tests](train_efficient_reasoning/tests/test_baselines.py), [checked-in figures](train_efficient_reasoning/figures/baselines_8b_run01/) |
| Offline evidence and routing tools | [Tool map](docs/user-guide.md#offline-audits-and-routing) | [Validation notes](docs/weekend/), [source-to-test index](docs/development/source-documentation.md) |

## Testing

[Run every offline suite](docs/testing.md#run-every-offline-suite) with
`scripts/verify_offline.py`. The full check uses the standard Python 3.13.2
environment and a separate Python 3.13.5 environment for the historical smoke
record. See the [per-suite validation results](docs/development/regression-validation.md)
and [file-by-file test and PR links](docs/development/source-documentation.md).

## Results and project history

- [Results and evidence map](docs/user-guide.md#find-and-interpret-results) distinguishes recorded experiments, synthetic examples, and branch-only work.
- [Final report](docs/final-report.md), [final presentation](docs/final-presentation.md), and [weekly tracker](docs/weekly-tracker.md) give the research context.
- [Proposal](docs/proposal-presentation.md), [midterm presentation](docs/midterm-presentation.md), [paper presentation](docs/paper-presentation.md), and [related work](docs/related-works.md) record earlier milestones.

Project team: Pranav Panicker, Shohini Rhea Sarkar, and Akash Wudali.
[Research contribution guidelines](AGENTS.md)

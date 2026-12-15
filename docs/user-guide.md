# Freeway user guide

Freeway is a seeded traffic simulator. Each study uses it to ask a different
question about reasoning, timing, or reading a board. To inspect the project
without an AI service, start with a recorded replay and then run the offline
verifier. Run commands from the repository root unless a command says otherwise.

## Install the standard environment

Use Git and Python **3.13.2**, the patch version used for the main offline suite.
The dependency lock includes the numerical, graphics, and plotting packages
needed by that suite. It installs RealtimeGym at revision
`3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b`. [Dependency files](../requirements-freeway.txt)

```sh
git clone https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments.git
cd ReasoningEffortInDynamicEnvironments
python3.13 --version
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-freeway.txt
python -m pip check
```

Use the executable for 3.13.2 explicitly if `python3.13 --version` reports a
different patch version. A display is only needed for interactive windows.
Offline tests, numeric replay, and headless figures can run without one.
Python 3.13.2 has been exercised on macOS locally and in hosted CI.
The [simulator setup notes](freeway_setup.md) describe the original environment.

| Task | Additional requirements |
|---|---|
| Standard offline tests, deterministic replay, and fake pilots | The standard environment |
| Complete test suite, including historical smoke | A separate Python 3.13.5 runtime with NumPy 2.2.6, pygame 2.6.1, and pinned simulator source. [Setup and command](testing.md#run-every-offline-suite) |
| Observation-age analysis from scored records | The standard environment includes scikit-learn, pandas, NumPy, and Matplotlib. Use the existing scored data or replay the archived model responses first. |
| Video export | Pillow, ffmpeg, matching replay input, and font files. [Video setup](../anticipate/video/VIDEO_SCRIPT.md) |
| Live local inference | Ollama and the exact model for the chosen experiment. The original pilot and the matched CPU run use `qwen3:4b-q4_K_M`. Decision-model and frozen actor/advisor runners have their own configuration. |
| Remote inference | A separately configured service and experiment budget. The linked runbooks document the settings used by their respective studies. [Observation-age runbook](../age_study/RUNPOD.md) · [DTF runbook](../dtf/RUNBOOK.md) |

## Run or replay a game offline

```sh
python replay_freeway.py evidence/freeway_20261008/live_01_seed0_tick2.json.gz
python run_scripted_freeway.py
```

The replay verifies **48 turns and 6 collisions** in the supplied recording.
The scripted run always moves up from the fixed Easy start and writes a
timestamped JSON log in `logs/`. The log includes observations before and after
each action, the cumulative score, collisions, and the terminal flag. Replay
that new log by passing its printed path to `replay_freeway.py`.

For a compatible decision-model trajectory, use
`python -m decision_model_experiments.replay PATH --verify-only`. The same
command opens the debugger when run without `--verify-only`. The two replay
commands read different log formats. [Decision-model replay controls](../decision_model_experiments/replay.md)

To rebuild tables and figures from recorded evidence, work on copies:

```sh
scratch=$(mktemp -d)
cp -R evidence/freeway_20261008 "$scratch/october"
cp -R results/final_baselines_cpu "$scratch/cpu"
python freeway_study.py summarize --output "$scratch/october"
python -m age_study.cpu_baselines_summary "$scratch/cpu"
printf 'Regenerated outputs in %s\n' "$scratch"
```

The October copy contains diagnostic and live CSV/JSON summaries. The CPU
copy contains `summary.csv`, matched-start coverage, and progress and cost figures
in PNG and SVG. The [October inventory](../evidence/freeway_20261008/README.md)
and [CPU report](../results/final_baselines_cpu/report.md) explain the units and
limitations.

## Try the study entry points

### Scenario bank and board representations

The [scenario tool](../freeway_scenarios.py) generates seeded situations with
restorable action prefixes and simulator-checked labels. Write a fresh bank
and replay any saved ID listed by its summary:

```sh
scenario_dir=$(mktemp -d)
python freeway_scenarios.py generate --file "$scenario_dir/scenarios.json"
python freeway_scenarios.py summary --file "$scenario_dir/scenarios.json"
```

The documented default generates 500 situations. Without `--file`, the tool
uses `data/freeway_scenarios.json`. A bank contains
related checkpoints from development games. Use the
[Stage A guide](stage-a.md) for six views of the same observable board and
[test_freeway_observations.py](../test_freeway_observations.py) for renderer checks.

### Observation age and worksheets

The checked-in snapshot bank and model replies are sufficient for offline
replay. Rebuild the scored decisions into a temporary directory before
using the demo. The worksheet smoke uses synthetic replies that exercise
the pipeline.

```sh
age_run=$(mktemp -d)
cp age_study/data/snapshots.jsonl age_study/data/calls.jsonl age_study/data/interrupts.jsonl "$age_run/"
python -m age_study.replay --data "$age_run" --procs 2
python -m age_study.demo --data "$age_run"
python -m age_study.worksheet.smoke_test --fake --n 1 --out-dir "$age_run/worksheet"
```

Replay writes `scored.jsonl`. The demo prints one saved board and how its
recorded actions fared at different updates and observation ages. The
worksheet writes one or more smoke records with answer and grading fields.
The [study plan](../age_study/PLAN.md), [paired data](../age_study/data/), and
[recorded analysis](../age_study/results/) cover the evaluation setup.
The current token-to-turn rate and split definitions live in
[common.py](../age_study/common.py). The GPU runbook includes historical
pilot settings. Use a fresh output directory when following it.

### Anticipatory reasoning and Diagnose-then-Fix

The anticipation runner compares when to plan under a logical token clock.
Its fake pilot writes synthetic per-case JSONL. DTF probes what failed in
board reading, forecasting, action choice, and timing before it evaluates
repairs. Its fake smoke writes a small local run directory.

```sh
pilot_dir=$(mktemp -d)
python -m anticipate.run_experiment --pilot --fake --variant A --workers 2 --out "$pilot_dir/anticipate.jsonl"
python -m dtf smoke --fake --run-dir "$pilot_dir/dtf"
```

The fake pilot writes 112 case records. DTF writes `train-smoke.jsonl` and a
local response cache. Use the [anticipatory tests](../anticipate/tests/) and
[saved planner checks](../anticipate/results/)
to inspect the timing logic. The [DTF runbook](../dtf/RUNBOOK.md) explains the
cache and the train, validation, and test roles. Its
[saved example outputs](../dtf/examples/fake_run/) are synthetic.

### Decision models and frozen actor/advisor runs

Use `--help` to see the supported experiment modes. These inspection
commands do not require a model:

```sh
python -m decision_model_experiments.experiment_runner --help
python -m decision_model_experiments.run_experiment_suite --help
python -m train_efficient_reasoning.run_baselines --help
```

The first two runners record individual episodes or matched comparisons.
The frozen package runs an actor/advisor grid and derives figures from
saved trajectory logs. Resume checks verify the implementation bytes,
configuration, and model identity. [Decision-runner specification](../decision_model_experiments/spec.md)
· [Frozen baseline guide](../train_efficient_reasoning/README.md)

### Optional local model check

With Ollama serving locally and `qwen3:4b-q4_K_M` installed, run the original
pilot's one-request smoke check:

```sh
python freeway_study.py smoke --output "$(mktemp -d)"
```

It writes `smoke.json` with the raw reply and reports whether it parses as a
legal action. It does not play an episode. For an actual game, see
`python run_model_freeway.py --help` and the [timing protocol](freeway_timing_study.md).
The four-way CPU study has its own commands, budget, and recorded model
identity. [CPU reproduction steps](../results/final_baselines_cpu/report.md#reproduction)

### Offline audits and routing

These small tools work on saved records or proposed configurations.
They are useful for reviewing evidence before interpreting results.

| Tool | What to inspect |
|---|---|
| [experiment_manifest.py](../experiment_manifest.py) | Required settings, seed splits, and comparison controls. [Manifest guide](weekend/run-manifest.md) |
| [evaluation_audit.py](../evaluation_audit.py) | Missing, ineligible, or damaged evidence in a proposed held-out bundle. [Completeness guide](weekend/evaluation-audit.md) |
| [observation_history.py](../observation_history.py) and [freshness_audit.py](../freshness_audit.py) | Exact-turn observations and age at action time. [History guide](weekend/observation-history.md) · [Freshness guide](weekend/freshness-audit.md) |
| [paired_comparison.py](../paired_comparison.py) | Matching, failures, denominators, and missing partners. [Comparison guide](weekend/paired-comparison.md) |
| [routing_rules.py](../routing_rules.py) | Standalone policy proposals with explicit thresholds and inputs. [Routing guide](weekend/routing-rules.md) |

## Find and interpret results

| What is available | Where to look | Scope |
|---|---|---|
| October Freeway pilot | [Evidence inventory](../evidence/freeway_20261008/README.md) and [timing report](freeway_timing_study.md) | Historical diagnostics and 15 recorded live games. Use the archived setup and checksums for reproduction. |
| Matched CPU baseline | [Report](../results/final_baselines_cpu/report.md) and [summary](../results/final_baselines_cpu/summary.csv) | Five-turn decision replay on 20 matched snapshots. Deliberate replies that exhausted the budget used the recorded Stay fallback. |
| Observation-age results | [Saved calls](../age_study/data/) and [analysis outputs](../age_study/results/) | Outcomes from replaying saved decisions at different observation ages and logical update rates. |
| Anticipatory planning | [Bounded planner records](../anticipate/results/) and [video walkthrough](../anticipate/video/VIDEO_SCRIPT.md) | This checkout contains bounded planner checks. The video guide identifies its separate trajectory inputs. |
| Decision-agent and frozen actor/advisor results | [Saved pressure comparison](../decision_model_experiments/hardcoded_reasoning_by_time_pressure.json) and [frozen plots](../train_efficient_reasoning/figures/baselines_8b_run01/) | Use each experiment's guide to interpret its settings and available evidence. |
| Historical smoke and fake DTF examples | [Smoke recording](../artifacts/freeway/smoke-seed0.jsonl) and [DTF examples](../dtf/examples/fake_run/) | Determinism and workflow checks. Fake outputs are synthetic fixtures. |

The experiment code in the README map is present on `main`. Some earlier
work is preserved in PR history. The Stage A question and request runner
files from [PR #52](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/52)
and [PR #53](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/53)
are absent from current `main`; use those PRs for the historical paths. The
older GPT-OSS pilot in [PR #31](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/31)
records timeouts and unrun questions. Read [the final report](final-report.md)
and [weekly tracker](weekly-tracker.md) for how the studies fit together.

## Verify and troubleshoot

- **Run all tests.** Use the two runtimes in the
  [testing guide](testing.md#run-every-offline-suite). Root-level unittest
  discovery covers only part of the repository.
- **Smoke fails on Python or NumPy provenance.** Use Python 3.13.5, NumPy
  2.2.6, pygame 2.6.1, and the pinned source from the
  [historical setup](freeway-setup.md). Keep the saved fixture intact.
- **Replay reports a state mismatch.** Check the pinned simulator revision,
  log type, and seed. A recorded action trace can reproduce transitions;
  it cannot regenerate an earlier model response.
- **A headless renderer fails.** For non-interactive pygame checks, set
  `SDL_VIDEODRIVER=dummy` and `PYGAME_HIDE_SUPPORT_PROMPT=1`. Interactive
  replay needs a display. Plot scripts use Matplotlib.
- **A summary will write into its input directory.** Make a scratch copy
  first. Prefixes such as `logs/` and temporary output directories keep new
  attempts separate from published evidence.
- **A model call fails.** Check the exact tag, endpoint, and settings in the
  corresponding runbook. Try replay or the fake pilot first to isolate local
  setup from live service issues.

For contributor review, see the [file-by-file test index](development/source-documentation.md)
and [offline validation report](development/regression-validation.md).

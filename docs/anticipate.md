# Think Earlier: timing the model's reasoning in Freeway

This page explains the anticipatory-reasoning study in `anticipate/`: what it
does, how to run it, what we found, and where every file lives.

## The idea in one paragraph

In Freeway the cars keep moving while the model thinks. Under our token clock,
an answer that takes `n` tokens lands `floor(n / r)` turns later, where `r` is
tokens per turn (4,000 slow, 1,000 medium, 250 fast). Asking the model about every
turn ("Think Now") means most answers describe a board that no longer exists.
Think Earlier keeps a simple safe rule in charge (up if safe, else stay, else down)
and uses a code forecaster to look 10 turns ahead. Only when that forecast shows a
trap (a turn where every move crashes) far enough ahead to finish thinking in time
does it ask the model for a short plan. The plan is cached and played on its turns.

## What is in the folder

| File | What it does |
|---|---|
| `forecast.py` | Rolls every car forward K turns and marks blocked lanes |
| `reflex.py` | The default rule and the trap detector (`reflex_path`) |
| `planner.py` | Landing-board projection, plan prompts (`board="landing"` or `"now"`), plan parsing, plan cache |
| `conditions.py` | Every agent condition, the fake and vLLM model adapters, the 6-turn code search |
| `play.py` | Plays one game under the token clock and logs every turn |
| `run_experiment.py` | Builds the pilot, final and ablation grids; resumable parallel runner |
| `check_forecast.py`, `check_reflex.py`, `check_planner.py` | Checks against the simulator and the prompt-variant pilot |
| `analysis/` | Summaries, figures, the no-model control (`scripted_retreat.py`) |
| `pod/` | Ablation runner. The original setup and launch scripts are archived with the run. |
| `video/` | Side-by-side replay videos and a guide for making them |
| `results/ablation/` | Raw logs, manifest and summaries of the ablation run |
| `tests/` | Offline tests (no GPU or model download needed) |

## Conditions

| Name in code | Name in the paper | When it calls the model | What board it shows |
|---|---|---|---|
| `fixed_budget` | Think Now | Every turn, as soon as the last answer lands | Current |
| `anticipatory` | Think Earlier | Only when a trap is more than ceil(B/r)+1 turns away | Forecast landing board |
| `anticipatory_nowboard` | Without forecast board | Same as Think Earlier | Current, plus "your plan starts N turns from now" |
| `anticipatory_periodic` | Without hazard trigger | Whenever no plan is pending or cached | Forecast landing board |
| `full_thinking`, `time_window`, `instant` | Other per-turn baselines | Every turn | Current |
| `reflex_only`, `code_planner` | References | Never | None |

## Results

Final study (2,016 runs, held-out seeds 2-7, prompt C), medium speed and B=1,000:
Think Now crossed 2/12 games with 22.3 crashes and 92,047 tokens per game; Think
Earlier crossed 11/12 with 0.5 crashes and 1,912 tokens.

Ablation (48 runs, same 12 games, December 13, vLLM 0.34.0, commit `3c9f47f`):

| Variant | Crossed | Crashes per game | Tokens per game |
|---|---|---|---|
| Think Now | 1/12 | 22.67 | 93,642 |
| Think Earlier | 11/12 | 0.42 | 2,075 |
| Without forecast board | 11/12 | 0.58 | 1,954 |
| Without hazard trigger | 6/12 | 8.42 | 14,720 |

The trigger is what matters. On all six easy games Think Earlier never called the
model, and on hard games it called it one to three times per game (13 times on
H4, the one game it lost). The no-model control in `analysis/scripted_retreat.py`
keeps the trigger and timing but always plans "down"; it also crossed 11/12. These
12 games were also used in the final study, so the ablation is exploratory.

## Reproduce

```sh
# offline, CPU only; write into a fresh directory
ablation_check=$(mktemp -d)
python scripts/verify_offline.py --suite anticipatory
python -m anticipate.run_experiment --ablation --fake --variant C --count
python -m anticipate.analysis.scripted_retreat --out "$ablation_check/scripted_retreat.csv"
python -m anticipate.analysis.summarize_ablation --results anticipate/results/ablation/ablation.jsonl \
  --out "$ablation_check/summary" --scripted "$ablation_check/scripted_retreat.csv"
```

`results/ablation/setup_ablation.sh` and `launch_ablation.sh` are the exact
scripts used on the pod; `manifest.json` records the git SHA, model, vLLM and
torch versions and GPU; `pip_freeze.txt` records the environment.
For the full-game archive, paired bootstrap and efficiency figure, follow the
[game robustness reproduction guide](game-robustness.md). Both analysis paths
use recorded data or scripted controls and make no model requests.

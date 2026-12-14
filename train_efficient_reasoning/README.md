# Frozen Freeway reasoning baselines

Five small modules implement a reasoning advisor, a non-thinking actor, a single
episode, a matched 30-episode sweep, and offline figures. Both roles default to
`qwen3:8b`; model names can be supplied independently. No training is implemented.

## Inspect the saved 30-episode sweep offline

The implementation is already on `main`; no merge from an agent branch is
needed. Follow the [standard installation](../docs/user-guide.md#install-the-standard-environment),
which includes Matplotlib. No model service is needed for this command:

```sh
python -m train_efficient_reasoning.analysis.actor_advisor --output-dir /tmp/actor-advisor-analysis
```

It replays all 30 archived trajectories, checks exact agreement with the
published plotting rows, and writes a six-row table and two contrasting traces.
See the [evidence inventory](evidence/actor_advisor_30/README.md) and
[submission audit](../docs/actor-advisor-validation.md). The nested analysis
package leaves the fingerprinted live-runner files unchanged.

## Run a new sweep (requires inference)

Then, **from the repository root**, with the Ollama application running and
`qwen3:8b` installed, run:

```sh
# Install plotting dependencies once; the project Freeway environment must exist.
.venv/bin/python -m pip install -r requirements-freeway.txt

# Start all 30 episodes. Choose a NEW output directory name.
.venv/bin/python -m train_efficient_reasoning.run_baselines \
  --reasoner-model qwen3:8b \
  --actor-model qwen3:8b \
  --output-dir train_efficient_reasoning/logs/baselines_my_run01
```

Run that command **once in one terminal**. It runs one episode at a time.
A second process on the same folder would run the pending episodes again and
write the same manifest. The runner creates the final output folder itself; an existing
folder is refused unless you explicitly resume. The full sweep may take hours.

Watch `summary.csv` in the run folder for progress. The terminal prints each job
start/finish; individual turn progress is in `trajectories/*.stdout.txt`.
Use **Ctrl-C** in the coordinator terminal to stop and preserve partial logs.

To continue that same run, including new attempts for interrupted/failed jobs:

```sh
.venv/bin/python -m train_efficient_reasoning.run_baselines \
  --reasoner-model qwen3:8b --actor-model qwen3:8b \
  --output-dir train_efficient_reasoning/logs/baselines_my_run01 \
  --resume --retry-failed
```

Completed jobs are skipped. Earlier failed/interrupted attempts remain saved.
Use `--resume` without `--retry-failed` to continue only jobs never started.
Models, prompts and implementation must match the original run manifest.

After episodes complete, generate the figures:

```sh
.venv/bin/python -m train_efficient_reasoning.create_plots \
  --log-dir train_efficient_reasoning/logs/baselines_my_run01 \
  --output-dir train_efficient_reasoning/figures/baselines_my_run01
```

Outputs are `baseline_metrics.png`, `baseline_metrics.svg`,
`reward_formula_sweep.png`, `reward_formula_sweep.svg`, and `plot_data.json`.
For a partial batch, both figures use completed episodes only. The baseline
figure shows coverage. At least one completed trajectory is required.

The agent's earlier batch `logs/baselines_20261202/` was stopped at the user's
request: two partial trajectories, 43 pending, zero completed. It is preserved
as interrupted evidence; use a fresh directory for your own full sweep.

The hypothesis is that larger revealed prefixes expose useful reasoning before
an action, reducing early collisions and improving reward. A plateau is possible
once an entire trace fits. These five maps are development starts, not held-out
evaluation, and one run per map does not establish model-output reproducibility.

## Historical sweep versus current prompts

The published `baselines_8b_run01` sweep was collected December 5, 2026.
Its advisor template hash is `335d479b24e09d9d4cceea9f66ddecd6241cdb0b65aa6cb93bc3ec91d02a25d1`;
the current implementation below has a different template. Use the archived
manifest and exact saved prompts when describing those results. All six
historical source fingerprints have matching per-file snapshots in
[evidence](evidence/actor_advisor_30/generation_source/README.md), but no single
Git commit matching the entire manifest was found. Current code replays the
saved actions; it does not recreate their original model generations. Do not
resume this historical batch with current code or relabel it as a new run.

## Frozen prompts and settings

The prompts come from the verified 266-reward development run, source commit
`e6225f649c2ad804e11c8643400b8860c11368b0`. The actor prompt is identical. The
advisor's cutoff-specific sentence was replaced by “revealed in chunks,” so the
same observation produces the same prompt at every cutoff. The advisor prompt
also appends the last three executed actions, each with the action, the player
y it was taken from, and whether that step collided. That section says these
are past outcomes for what worked and what did not, and that an action letter
is not good or bad solely because it appears there. This is a new frozen
baseline version, not a claim that fresh calls will reproduce the earlier 266.
No prompts are accepted from CLI arguments. Actual expanded prompts are logged.

- Prompt version: `266-brief-cutoff-independent-v1`.
- Actor template SHA256: `6e0d863d47e9a01a4e206bfa9b84a63eec227bd46faa05d0a59d8acd311e43ae`.
- Advisor template SHA256: `07ae3119e1ba039f88c18680f57aa7aa6ac5129e03d43c376f0e10f45417491b`.
- Advisor: thinking on, generation ceiling 8192 native model tokens.
- Actor: thinking off, ceiling 16 native model tokens; only U/D/S parses.
- Both: context 16384, temperature 0.6, model sampling seed 0.
- Full numeric environment state is included; only redundant ASCII is omitted.
- The 20-word instruction inherited from the prompt is a target, not a hard cap.

Time pressure is the number of **new whitespace words revealed per action**,
matching `decision_model_experiments`. It is not the generation ceiling or native
model tokenizer count. The advisor generates once; the runner reveals cumulative
chunks while the actor sees fresh state and steps the game. Once a trace is fully
revealed, a new trace is generated from the latest observation. Model latency does
not itself advance this discrete environment.

## Interfaces

- `Actor(model).act(observation, revealed_reasoning="") -> U/D/S`. Model responses,
  prompts, contexts and parse/fallback status remain on the instance. Invalid
  replies use a recorded S fallback; network errors stop an episode with failure.
- `Advisor(model).think(observation, action_history=None) -> str`. Returns hidden
  thinking plus final content, including truncated traces. It never executes a
  move. `action_history` is the actions already taken; only the last three are
  written into the prompt. Each entry needs `action`, `y`, and a bool
  `collision`. The runner fills this from the episode steps.
- `run_experiment(seed=..., time_pressure=..., log_path=..., reasoner_model=...,
  actor_model=...) -> dict`. Returns `y_max`, `t`, `collisions`, `status`, and
  `episode` (the canonical saved JSON). It does not compute a reward. Injectable
  transports/agents/environment support offline tests; production prompts freeze.
- `run_baselines(output_dir, ...) -> manifest`. Calls `run_experiment` directly,
  one episode at a time.
- `create_plots(log_dir, output_dir) -> paths`. Replays completed logs, validates
  their configuration/metrics, then writes the baseline PNG/SVG, the candidate
  reward-formula sweep, and exact plotting data.

## Run

Use the existing project environment and installed Ollama model; no model is
downloaded by these scripts. Add plotting dependencies once:

```sh
.venv/bin/python -m pip install -r requirements-freeway.txt
```

Additional commands from the repository root:

```sh
.venv/bin/python -m train_efficient_reasoning.run_single_experiment \
  --reasoner-model qwen3:8b --actor-model qwen3:8b \
  --seed 1 --time-pressure 256 \
  --log-path train_efficient_reasoning/logs/single/seed_1_tp_256.json

.venv/bin/python -m train_efficient_reasoning.run_baselines \
  --reasoner-model qwen3:8b --actor-model qwen3:8b \
  --output-dir train_efficient_reasoning/logs/baselines_run01

.venv/bin/python -m train_efficient_reasoning.create_plots \
  --log-dir train_efficient_reasoning/logs/baselines_run01 \
  --output-dir train_efficient_reasoning/figures/baselines_run01
```

The grid is cutoffs **256, 128, 64, 32, 16, 8**, each on selectors
**0, 1, 2, 3, 4**: 30 episodes. Actual simulator seeds are logged. All five maps at
one cutoff finish before the next smaller cutoff starts. Start one coordinator
for a folder; it runs one episode at a time. Wall time depends on actual generated trace lengths.

Use `--resume` with the same output directory to continue missing jobs. To retry
failed/interrupted jobs, explicitly add `--retry-failed`; each retry gets a new
attempt filename and retains the previous log. Model digests, prompts and fixed
settings must still match the original manifest. There are no automatic retries.
Ctrl-C interrupts the active episode and preserves its partial log. An API error
is a failed job; failed/missing outcomes never count as completed results.

## Logs, reward and figures

Each run directory contains `manifest.json`, a 30-row `summary.csv`, and:

```text
trajectories/seed_0_tp_256.json.gz
trajectories/seed_0_tp_256.stdout.txt
...
trajectories/seed_4_tp_8.json.gz
```

The manifest records model digests/metadata, prompt hashes, runtime/source
provenance, planned cells, attempts and job status. Trajectories checkpoint exact
prompts, reasoning, revealed prefixes, actions, before/after states, collisions,
generation errors and usage. An interrupted in-flight response remains missing.
Usage excludes separately logged warmups; unreturned requests have unknown cost.

Each episode records `y_max`, `t`, and `collisions` and does not score them.
`t` is the turn count, also saved as `turns` so replay can check it. Timeouts
use t=100. y_max is the maximum observed player y, including y=9 on a verified
successful final U despite the empty terminal observation. Collision counts are
derived from recorded steps even after interruption. `run_experiment` returns
those three values in a dictionary, with `status` and the saved `episode`.

Callers combine the values. The baseline table and figures score a completed
episode as `reward = 100 - t`. Incomplete or failed trajectories stay unscored.
`summary.csv` and `plot_data.json` copy `t`, `turns`, `y_max`, `collisions`, and
`final_score` from the trajectory summary. `turns` equals `t`. `native_game_score`
equals `final_score`. Figures read those trajectory logs through `manifest.json`,
not `summary.csv`. `y_max` and `collisions` stay on their own figure panels.

`reward_formula_sweep` applies a second, experimental score to those same
completed logs:

```text
R = γ(100 − t) + α y_max − β n_collisions
```

`t`, `y_max`, and `n_collisions` come from the trajectory. `γ`, `α`, and `β`
are a fixed grid in `create_plots.py`: γ ∈ {0, 1, 3}, α ∈ {0, 1, 5, 10},
β ∈ {0, 2, 10}. That grid includes the baseline (1, 0, 0) and the frozen actor
prompt (3, 1, 2). It is not fit to the logs. The top panel is the mean of each
term. The heatmap is the total on each completed trajectory. Exact scores are
under `formula_sweep` in `plot_data.json`. The total increases with γ and α and
decreases with β, so the largest cell is not a chosen optimum. Compare how
large each term is on the logged outcomes.

Figures show per-map values and the mean of completed maps, with sample counts;
missing/failed cells are gaps rather than zero values. They are descriptive,
not confidence intervals. Plot data includes every cell's status. Plotting makes
no model calls and rejects damaged or mismatched completed trajectories.

The existing replay GUI supports these compressed logs:

```sh
.venv/bin/python -m decision_model_experiments.replay \
  train_efficient_reasoning/logs/baselines_run01/trajectories/seed_1_tp_256.json.gz
```

## Task allowance and acceptance

The authorized compute is 30 local episode attempts, at most 100 turns each,
one episode at a time; no paid APIs, model training, downloads or held-out tuning.
Stop after all planned jobs have recorded outcomes, or on user interruption.
Retries require an explicit invocation and remain separate attempts.

Acceptance: independent model selection, frozen prompts, correct cumulative
revelation/freshness, recorded y_max/t/collisions with caller-side reward, faithful failure logs, one episode at a time,
30 matched grid cells, replay verification, and figures rebuilt from saved data.
Dependencies are the existing pinned Freeway installation and Matplotlib 3.11.2.

Offline checks use synthetic model responses and real simulator replay:

```sh
.venv/bin/python -m unittest train_efficient_reasoning.tests.test_baselines -v
```

Code and verification are Codex-assisted. See the [validation handoff](../docs/actor-advisor-validation.md)
for actual commands, evidence, costs and remaining uncertainty.


## Byte-fingerprinted implementation files

The baseline manifest records the SHA-256 of every top-level Python file in
this package. Resuming a saved batch requires those hashes to match. Keep
these source files byte-identical when documenting an existing baseline. The
file-level descriptions below apply to the pinned implementation. The
[baseline suite](tests/test_baselines.py) uses synthetic model replies, real
simulator replay, and temporary logs. The original suite was added in
[PR #63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63).

| File | Purpose, inputs, and outputs | Verification |
|---|---|---|
| [`__init__.py`](__init__.py) | Package marker for the frozen baseline modules. Import an individual module to run an experiment. | Imports exercised by the baseline suite. |
| [`actor.py`](actor.py) | Constructs the fixed actor prompt from current Freeway context and returns a legal action or recorded fallback using a thinking-disabled client. Import `Actor`. The model transport can be stubbed. | Actor prompt identity, valid actions, and fallback tests. |
| [`advisor.py`](advisor.py) | Produces a frozen advisor trace from the observable board and recent action outcomes. Import `Advisor`. Prompt settings are shared across runs. | Distinct model selection, exact history, and truncated traces. |
| [`models.py`](models.py) | Empty reserved module with no implementation, public command, or inputs. The working model client lives in `decision_model_experiments/models.py`. | No direct behavior to unit test. |
| [`run_single_experiment.py`](run_single_experiment.py) | Runs one seeded episode with the fixed agents. Use `python -m train_efficient_reasoning.run_single_experiment --help`. The output is replay-compatible JSON and preserves partial runs. Live execution requires local model metadata and inference. | Replays, terminal and interrupted outcomes, advisor refresh, and model failure tests. |
| [`run_baselines.py`](run_baselines.py) | Schedules one seeded episode per cutoff and map, checkpoints a manifest, and builds matched summaries. Use `python -m train_efficient_reasoning.run_baselines --help`. Resume requires the exact manifest, configuration, model digests, and Python source fingerprints. | Grid and queue ordering, retries, provenance, and missing-result tests. |
| [`create_plots.py`](create_plots.py) | Validates saved episodes and uses Matplotlib to generate baseline and reward-sweep figures. Use `python -m train_efficient_reasoning.create_plots --help`. Plot inputs are a saved log directory and its manifest. | Frozen-baseline plot tests use real replayed logs and retain missing cells as gaps. |

[PR #76](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/76) proposes a regression test for refusing resume after a source fingerprint mismatch. It uses a temporary manifest and confirms the runner starts no episode and leaves the recorded manifest intact.

Offline analysis: [`analysis/actor_advisor.py`](analysis/actor_advisor.py) reads the saved
manifest and trajectories and writes aggregates, trace values and figures.
Checks: [`tests/test_saved_analysis.py`](tests/test_saved_analysis.py).

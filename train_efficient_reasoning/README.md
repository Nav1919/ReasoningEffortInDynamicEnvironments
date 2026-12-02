# Frozen Freeway reasoning baselines

Five small modules implement a reasoning advisor, a non-thinking actor, a single
episode, a matched 45-episode sweep, and offline figures. Both roles default to
`qwen3:8b`; model names can be supplied independently. No training is implemented.

The hypothesis is that larger revealed prefixes expose useful reasoning before
an action, reducing early collisions and improving reward. A plateau is possible
once an entire trace fits. These five maps are development starts, not held-out
evaluation, and one run per map does not establish model-output reproducibility.

## Frozen prompts and settings

The prompts come from the verified 266-reward development run, source commit
`e6225f649c2ad804e11c8643400b8860c11368b0`. The actor prompt is identical. The
advisor's cutoff-specific sentence was replaced by “revealed in chunks,” so the
same observation produces the same prompt at every cutoff. This is a new frozen
baseline version, not a claim that fresh calls will reproduce the earlier 266.
No prompts are accepted from CLI arguments. Actual expanded prompts are logged.

- Prompt version: `266-brief-cutoff-independent-v1`.
- Actor template SHA256: `6e0d863d47e9a01a4e206bfa9b84a63eec227bd46faa05d0a59d8acd311e43ae`.
- Advisor template SHA256: `335d479b24e09d9d4cceea9f66ddecd6241cdb0b65aa6cb93bc3ec91d02a25d1`.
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
- `Advisor(model).think(observation) -> str`. Returns hidden thinking plus final
  content, including truncated traces. It never executes a move.
- `run_experiment(seed=..., time_pressure=..., log_path=..., reasoner_model=...,
  actor_model=...) -> dict`. Returns the canonical saved JSON episode. Injectable
  transports/agents/environment support offline tests; production prompts freeze.
- `run_baselines(output_dir, workers=1, ...) -> manifest`. Separate child processes
  run the same single-episode CLI. Worker count is restricted to 1 or 2.
- `create_plots(log_dir, output_dir) -> paths`. Replays completed logs, validates
  their configuration/metrics, then writes PNG/SVG plus exact plotting data.

## Run

Use the existing project environment and installed Ollama model; no model is
downloaded by these scripts. Add plotting dependencies once:

```sh
.venv/bin/python -m pip install -r train_efficient_reasoning/requirements.txt
```

From the repository root:

```sh
python -m train_efficient_reasoning.run_single_experiment \
  --reasoner-model qwen3:8b --actor-model qwen3:8b \
  --seed 1 --time-pressure 256 \
  --log-path train_efficient_reasoning/logs/single/seed_1_tp_256.json

python -m train_efficient_reasoning.run_baselines \
  --reasoner-model qwen3:8b --actor-model qwen3:8b --workers 2 \
  --output-dir train_efficient_reasoning/logs/baselines_run01

python -m train_efficient_reasoning.create_plots \
  --log-dir train_efficient_reasoning/logs/baselines_run01 \
  --output-dir train_efficient_reasoning/figures/baselines_run01
```

The grid is cutoffs **2048, 1024, 512, 256, 128, 64, 32, 16, 8**, each on selectors
**0, 1, 2, 3, 4**: 45 episodes. Actual simulator seeds are logged. All five maps at
one cutoff finish before the next smaller cutoff starts. Run one coordinator at
a time; it launches at most two games. A run-directory lock prevents duplicate
coordinators for that batch. Wall time depends on actual generated trace lengths.

Use `--resume` with the same output directory to continue missing jobs. To retry
failed/interrupted jobs, explicitly add `--retry-failed`; each retry gets a new
attempt filename and retains the previous log. Model digests, prompts and fixed
settings must still match the original manifest. There are no automatic retries.
Ctrl-C signals both active children and preserves partial logs. A child API error
is a failed job; failed/missing outcomes never count as completed results.

## Logs, reward and figures

Each run directory contains `manifest.json`, a 45-row `summary.csv`, and:

```text
trajectories/seed_0_tp_2048.json.gz
trajectories/seed_0_tp_2048.stdout.txt
...
trajectories/seed_4_tp_8.json.gz
```

The manifest records model digests/metadata, prompt hashes, runtime/source
provenance, planned cells, attempts and job status. Trajectories checkpoint exact
prompts, reasoning, revealed prefixes, actions, before/after states, collisions,
generation errors and usage. An interrupted in-flight response remains missing.
Usage excludes separately logged warmups; unreturned requests have unknown cost.

`reward = 3*(100-t) + y_max - 2*collisions`. Timeouts use t=100. y_max is the maximum
observed player y, including y=9 on a verified successful final U despite the empty
terminal observation. Incomplete/failed trajectories have null reward. Collision
counts are derived from recorded steps even after interruption. `final_score`
is the simulator's native score, kept separate from the custom reward.

Figures show per-map values and the mean of completed maps, with sample counts;
missing/failed cells are gaps rather than zero values. They are descriptive,
not confidence intervals. Plot data includes every cell's status. Plotting makes
no model calls and rejects damaged or mismatched completed trajectories.

The existing replay GUI supports these compressed logs:

```sh
python -m decision_model_experiments.replay \
  train_efficient_reasoning/logs/baselines_run01/trajectories/seed_1_tp_256.json.gz
```

## Task allowance and acceptance

The authorized compute is 45 local episode attempts, at most 100 turns each and
two active games; no paid APIs, model training, downloads or held-out tuning.
Stop after all planned jobs have recorded outcomes, or on user interruption.
Retries require an explicit invocation and remain separate attempts.

Acceptance: independent model selection, frozen prompts, correct cumulative
revelation/freshness, corrected reward, faithful failure logs, cap of two,
45 matched grid cells, replay verification, and figures rebuilt from saved data.
Dependencies are the existing pinned Freeway installation and Matplotlib 3.11.2.

Offline checks use synthetic model responses and real simulator replay:

```sh
python -m unittest train_efficient_reasoning.tests.test_baselines -v
```

Code and verification are Codex-assisted. See HANDOFF.md for actual commands,
failures, live-run coverage, artifact locations, usage and remaining uncertainty.

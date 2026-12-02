# Frozen baseline implementation handoff

Implementation and verification are OpenAI Codex-assisted; human review required.
Worktree: /private/tmp/freeway-efficient-reasoning-baselines.
Branch: agent/efficient-reasoning-baselines. Base: 30ec166.

The user selected the existing train_efficient_reasoning package and the best
prompts from the verified 266-reward run. The actor prompt was compared against
the expanded saved prompt and matches exactly. Only the advisor's explicit
cutoff wording was removed, per the reviewed architecture, to isolate the reveal
schedule. See README.md for public interfaces, fixed settings, dependencies,
hypothesis, acceptance checks, compute allowance and stop condition.

## Actual checks before live inference

- Compilation: python -m compileall -q train_efficient_reasoning passed.
- Actor and batch --help entry points passed.
- Initial 12 new tests: one error in in-memory replay of simulator tuples versus
  JSON lists. Fixed run_experiment to return its canonical saved JSON data.
- Rerun: all 12 new tests passed.
- Expanded run with existing actor/model/runner/replay suites: 132 tests passed.
- Further grid-integrity/missing-log check: 133 tests passed in 11.410 seconds.
- Final preflight: 133 tests passed in 12.195 seconds, including frozen
  implementation fingerprints. Output: verification/preflight.txt.
- git diff --check passed at the tested milestone.

Exact final command:

    MPLCONFIGDIR=/private/tmp/freeway-matplotlib /Users/akashwudali/ReasoningEffortInDynamicEnvironments/.venv/bin/python -m unittest train_efficient_reasoning.tests.test_baselines tests.test_actor_agent tests.test_reasoning_actor_agent tests.test_experiment_runner tests.test_decision_models tests.test_decision_replay -q

Synthetic model responses used in offline tests are not baseline evidence.
Production package code, tests, dependency pin and navigation are tracked.
The existing main-checkout empty/untracked placeholders were left untouched.

Matplotlib 3.11.2 was installed into the existing project virtual environment,
adding contourpy 1.4.0, cycler 0.12.1, fonttools 4.69.1, kiwisolver 1.5.1 and
pyparsing 3.3.3. NumPy, pygame, simulator source and model weights were unchanged.
Existing package dependencies remain supplied by requirements-freeway.txt.

## Live baseline plan and status

45 local attempts: 2048,1024,512,256,128,64,32,16,8 new reasoning words per turn,
each on development selectors 0..4; at most two child games, maximum 100 turns
per trajectory. Fixed model seed 0, context 16384, temperature 0.6, advisor
ceiling 8192 thinking-on and actor ceiling 16 thinking-off. No paid APIs.

Run directory: train_efficient_reasoning/logs/baselines_20261202/.
Manifest contains model digests, runtime/source fingerprints and all 45 cells.
summary.csv and per-job .json.gz/.stdout.txt preserve progress and errors.
Failed/interrupted jobs are not successful observations; no reward is assigned.
Implementation milestone commit: 86aa52c.

The batch was started with two workers, then explicitly stopped at the user's
request on 2026-12-02 at 18:56:50 UTC. The coordinator and both child games
terminated. A subsequent process inventory confirmed no live package runners.
The existing replay GUIs and Ollama server were left untouched.

Actual coverage: zero completed episodes, two interrupted cutoff-2048 episodes
(selectors 0 and 1), 43 pending jobs. Each interrupted trajectory recorded one
turn and zero collisions; rewards remain null. Both partial trajectories passed
offline ReplayTrace verification. No baseline result or research figure is claimed.

Recorded decision usage: 6,147 input and 2,726 output tokens, excluding separately
logged warmups and unknown in-flight interrupted responses. No paid API calls;
local energy cost was not measured. Interruption logs, stdout, manifest and
45-row summary are retained under logs/baselines_20261202/. These files are
explicitly tracked as interrupted evidence despite the general logs ignore rule.

No further live inference will be started by the agent for this request. The user
will run the baselines on their own branch using the README quick start, a fresh
output directory, and at most two workers. The main checkout's original empty,
untracked placeholder files remain untouched; README explains the merge review
step and how to handle those placeholders without losing user changes.

Full repository discovery and held-out validation are not included. Each map
has one inference trajectory per cutoff, so sampling variation remains unknown.
No self-approval, push or merge has been performed.

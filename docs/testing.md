# Check the saved Freeway experiments

## Run every offline suite

Activate the full Python 3.13.2 environment from the README. Install the
historical smoke requirements separately with Python 3.13.5 and make the
pinned RealtimeGym source available as described in the
[smoke setup](freeway-setup.md). For example, with both Python runtimes
available and a local checkout of the pinned revision:

```sh
/path/to/python3.13.5 -m venv .venv-smoke
.venv-smoke/bin/python -m pip install -r requirements-freeway-smoke.txt
python scripts/verify_offline.py \
  --smoke-python .venv-smoke/bin/python \
  --smoke-pythonpath /path/to/pinned/RealtimeGym/src
```

The command runs the root, decision-model, observation-age, worksheet,
anticipatory, Diagnose-then-Fix, frozen-baselines, and historical smoke suites.
It prints counts by suite and returns a failing status for a failed suite or
empty discovery. The smoke fixture compares the interpreter and dependency
versions, so its Python 3.13.5, NumPy 2.2.6 and pygame 2.6.1 are required.
The main suite uses the full dependency lock, including plotting libraries.
CI invokes the same verifier in two steps. It finishes historical smoke
before switching to Python 3.13.2 for the remaining suites.

See the [Phase 2B baseline](offline-verification-baseline.md) for measured
counts, discovery omissions, and checks that require live infrastructure.

## Targeted offline checks

Run `python -m unittest discover -v` for root and importable-package discovery.
Use the complete command above for a full check.

The saved-Freeway checks run without Ollama or model downloads. They check
the game rules, action parsing, timing calculations, and all 15 saved game replays.
They also rebuild the saved tables in a temporary folder and check every published
file against its saved checksum. Deliberately damaged records must fail replay.
`tests/test_decision_models.py` adds offline checks for the shared Ollama
reasoning and instant-model clients and strict action parsing.
`tests/test_observer_agent.py` stubs that client and checks the observer
prompt asks for reasoning only.
`tests/test_advisor_agent.py` checks the advisor prompt asks for a lane
forecast several turns ahead and that `advise` returns the final answer
without the reasoning trace. `tests/test_generic_advisor_agent.py` checks the fixed
advice string.
`tests/test_actor_agent.py` stubs the same client and checks the actor
asks for only U/D/S, rejects prose or truncated replies, and falls back to S.
`tests/test_reasoning_actor_agent.py` checks the Qwen actor uses the same
board reading, calls the reasoning model, accepts only a finished letter,
and falls back to S.
`tests/test_experiment_runner.py` checks the runner-owned reveal schedule
(`x=10`, `time_pressure=3` → prefixes of length 3, 6, 9, 10; empty or
short traces do not invent extra steps) using the named `whitespace`
approximation, and that `build_actor_context` includes the live observation
in every experiment and adds advice or an observer trace for `--advisor`,
`--generic`, and `--observer`. It also runs the episode loop with stub
agents: `--state` never calls a second model; the inner loop uses the
actual token count and asks again after that text is fully revealed;
ending mid-trace does not call `act` again; a stubbed episode writes the
expected JSON keys; and a RealtimeGym reset/step smoke uses those stubs.
Those tests also do not call Ollama.
`tests/test_run_experiment_suite.py` stubs that runner and checks the matched
comparison: player y over time, final scores kept inside one environment seed,
and per-seed move distributions. It does not call a model.

```sh
python -m unittest tests.test_decision_models tests.test_observer_agent tests.test_advisor_agent tests.test_generic_advisor_agent tests.test_actor_agent tests.test_reasoning_actor_agent tests.test_experiment_runner tests.test_run_experiment_suite -v
```

For example, changing a saved collision from true to false must be detected.
These checks confirm that the saved results can be checked. They do not show that
the AI plays well. The complete suite runs automatically for pull requests.


Decision-model trace replay adds offline integrity and GUI checks:

```sh
python -m unittest discover -s tests -p 'test_decision_replay.py' -v
```

`tests/test_decision_replay.py` uses real seeded simulator transitions and explicitly
synthetic model text. It rejects damaged evidence, retains partial/failed episodes,
checks exact saved prompts and revealed reasoning, and exercises pygame input and
rendering through dummy SDL drivers. See the [replay guide](../decision_model_experiments/replay.md)
and [actual validation record](../decision_model_experiments/replay-handoff.md).

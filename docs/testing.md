# Check the saved Freeway experiments

First follow the installation steps in the README. Then run:

```sh
python -m unittest discover -v
```

The saved-Freeway checks run without Ollama or model downloads. They check
the game rules, action parsing, timing calculations, and all 15 saved game replays.
They also rebuild the saved tables in a temporary folder and check every published
file against its saved checksum. Deliberately damaged records must fail replay.
`tests/test_decision_models.py` adds offline checks for the shared Ollama
reasoning and instant-model clients and strict action parsing.
`tests/test_observer_agent.py` stubs that client and checks the observer
prompt asks for reasoning only.
`tests/test_advisor_agent.py` checks the advisor prompt asks for reusable
mechanics advice and that `advise` returns the final answer without the
reasoning trace. `tests/test_generic_advisor_agent.py` checks the fixed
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
the AI plays well. The same command runs automatically for each pull request.


Decision-model trace replay adds offline integrity and GUI checks:

```sh
python -m unittest discover -s tests -p 'test_decision_replay.py' -v
```

`tests/test_decision_replay.py` uses real seeded simulator transitions and explicitly
synthetic model text. It rejects damaged evidence, retains partial/failed episodes,
checks exact saved prompts and revealed reasoning, and exercises pygame input and
rendering through dummy SDL drivers. See the [replay guide](../decision_model_experiments/replay.md)
and [actual validation record](../decision_model_experiments/replay-handoff.md).


## Think Earlier and its analysis code

```sh
python -m unittest anticipate.tests.test_forecast anticipate.tests.test_reflex \
  anticipate.tests.test_planner anticipate.tests.test_experiment \
  anticipate.tests.test_ablation anticipate.tests.test_analysis anticipate.tests.test_fidelity_and_cli -v
```

These 61 tests need no GPU and no model download. They check that the forecaster
matches the simulator car by car, that the default rule replays exactly and every
detected trap really crashes all three moves, that answers land on the turn the
token clock predicts, that plans override the default rule and are cleared by a
crash, that reruns and resumes give identical logs, that the ablation conditions
trigger and time their plans exactly like Think Earlier, that Think Earlier's
prompt is byte-identical to the one used in the final study, and that the
summary scripts produce the right counts, CSVs and figures from small hand-made
logs.

## Coverage

```sh
python -m pip install coverage
COVERAGE_FILE=/tmp/.coverage python -m coverage run -m unittest \
  $(ls tests/test_*.py anticipate/tests/test_*.py dtf/tests/test_*.py age_study/tests/test_*.py test_*.py | sed 's#/#.#g; s#\.py$##')
COVERAGE_FILE=/tmp/.coverage python -m coverage report --omit='*/tests/*,test_*.py'
```

On December 13, with Python 3.13, this ran 275 tests with 80% line coverage of
the research code (the `anticipate` package alone: 74%; its core modules
`forecast`, `planner`, `play`, `reflex`, `run_experiment` and the analysis scripts:
93-100%). Not covered by tests: `visualize.py` and `motivation_deadline.py`
(plotting scripts that read the full age-study data) and parts of the command-line
checkers. One smoke test, `tests.test_freeway_smoke`, compares package versions
recorded by two command-line runs and fails when the shell's `python` and the test
interpreter come from different environments.

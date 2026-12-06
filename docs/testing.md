# Check the saved Freeway experiments

First follow the installation steps in the README. Then run:

```sh
python -m unittest discover -v
```

Also run the separate offline suite under `tests/`, including the Freeway
smoke suite:

```sh
python -m unittest discover -s tests -v
```

Root-level discovery does not recurse into the non-package `tests/` folder,
so both commands are needed. The Freeway smoke suite requires the
[pinned headless runtime](freeway-setup.md).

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

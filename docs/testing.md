# Run the offline checks

The offline suite checks simulator transitions, model adapters with fake
responses, research output contracts, and saved evidence. It makes no model
requests. Start with the [standard Python 3.13.2 environment](user-guide.md#install-the-standard-environment).

## Run every offline suite

The historical smoke replay also compares the runtime versions recorded in
its fixture. It needs Python **3.13.5**, NumPy **2.2.6**, pygame **2.6.1**, and
the pinned RealtimeGym source. Leave the standard environment active while
creating a separate smoke environment. Replace `/path/to/python3.13.5` with
the full path to that interpreter:

```sh
smoke_work=$(mktemp -d)
smoke_source="$smoke_work/RealtimeGym"
revision=3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b
/path/to/python3.13.5 -m venv "$smoke_work/venv"
"$smoke_work/venv/bin/python" -m pip install -r requirements-freeway-smoke.txt
git init -q "$smoke_source"
git -C "$smoke_source" fetch --depth 1 https://github.com/SALT-NLP/RealtimeGym.git "$revision"
git -C "$smoke_source" checkout --detach "$revision"
python scripts/verify_offline.py \
  --smoke-python "$smoke_work/venv/bin/python" \
  --smoke-pythonpath "$smoke_source/src"
```

The verifier uses headless SDL and prints counts for each of the eight suites.
It returns a failing status if any suite fails or collects no tests. Hosted
CI invokes the same verifier in stages so it can finish the historical check
before switching Python versions. [Workflow](../.github/workflows/offline-tests.yml)
· [Historical smoke setup](freeway-setup.md)

## Run targeted offline checks

Use these from the standard environment. The historical smoke suite is
included through the separate runtime above. For individual suites on a
headless machine, set `SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`, and
`PYGAME_HIDE_SUPPORT_PROMPT=1`.

| Suite | Command |
|---|---|
| All standard suites | `python scripts/verify_offline.py --standard-only` |
| Core Freeway and audits | `python scripts/verify_offline.py --suite root` |
| Decision models, setup, and verifier | `python scripts/verify_offline.py --suite decision-model` |
| Observation age and CPU baselines | `python scripts/verify_offline.py --suite observation-age` |
| Worksheets | `python scripts/verify_offline.py --suite worksheet` |
| Anticipatory reasoning | `python scripts/verify_offline.py --suite anticipatory` |
| Diagnose-then-Fix | `python scripts/verify_offline.py --suite diagnose-then-fix` |
| Frozen actor/advisor baselines | `python scripts/verify_offline.py --suite frozen-baselines` |

For a single file, run `python -m unittest discover -s tests -p 'test_decision_replay.py' -v`,
for example. The replay tests use deterministic simulator moves and synthetic
model text. They validate recorded prompts, detect damaged logs, and exercise
the debugger with dummy SDL drivers. [Replay guide](../decision_model_experiments/replay.md)

The [baseline report](offline-verification-baseline.md) records what the
original root-only discovery omitted. The [regression validation report](development/regression-validation.md)
records the expanded local suite, and the [source-to-test index](development/source-documentation.md)
lists exact test files and corresponding PRs.

## Actor–advisor submission validation (December 14, 2026)

From the repository root in the standard environment:

```sh
python scripts/verify_offline.py --standard-only
python -m train_efficient_reasoning.analysis.actor_advisor --output-dir /tmp/actor-advisor-analysis
python -m decision_model_experiments.replay train_efficient_reasoning/evidence/actor_advisor_30/trajectories/seed_1_tp_64.json.gz --verify-only
```

The first command exercises seven standard suites. This audit passed 411 tests
(407 unchanged tests and four new saved-analysis checks), with zero failures,
errors or skips. The new checks reject incomplete/duplicate/missing cells,
retain timeouts in the five-map denominator, replay all 30 raw episodes and
reject disagreement with published metrics. Exact output, the Python/runtime
versions, and limits are in the [validation handoff](actor-advisor-validation.md).
The historical smoke suite was not rerun on its required separate runtime;
these counts do not replace earlier eight-suite or coverage records.

The older `anticipatory-reasoning` branch has no `scripts/verify_offline.py`
or frozen-baselines package. Use the exact main-based PR revision for these
commands. The report PDF and ablation evidence are on a separate version;
see [the report handoff](final-report.md) for explicit links.

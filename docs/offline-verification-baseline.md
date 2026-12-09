# Offline verification baseline

Baseline revision `9fc18c53c1d2f47a5019a9f041c713cc462c815d` was tested before
adding the shared command. The hypothesis was that explicit suite discovery
would recover tests missed by root discovery without changing test behavior.
Acceptance requires the same suite counts and outcomes before and after the
workflow change, a separate pinned smoke runtime, and an unchanged research
implementation and evidence tree.

## Local baseline results

Each suite was loaded and run independently using `unittest` before changing
the repository. The local standard environment used Python 3.13.2, NumPy 2.5.4 from the plotting overlay,
pygame 2.6.1, Matplotlib 3.11.2, and RealtimeGym revision
`3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b`. The historical smoke check used
Python 3.13.5, NumPy 2.2.6, pygame 2.6.1 and the selected source from that same
upstream revision. SDL used the dummy drivers and the pygame banner was hidden.

| Suite | Collected | Passed | Failed or errored | Skipped | Omitted by old CI discovery |
|---|---:|---:|---:|---:|---:|
| Root modules | 85 | 85 | 0 | 0 | 0 |
| Decision-model tests | 163 | 163 | 0 | 0 | 163 |
| Observation age | 12 | 12 | 0 | 0 | 0 |
| Worksheets | 21 | 21 | 0 | 0 | 21 |
| Anticipatory reasoning | 37 | 37 | 0 | 0 | 37 |
| Diagnose-then-Fix | 24 | 24 | 0 | 0 | 24 |
| Frozen baselines | 16 | 16 | 0 | 0 | 0 |
| Historical smoke | 7 | 7 | 0 | 0 | 7 |
| **Total** | **365** | **365** | **0** | **0** | **252** |

The old workflow command, `python -m unittest discover -v`, collected 113
tests from the root, observation-age, and frozen-baseline groups. It missed
the test directories that were outside that discovery path. The explicit
baseline covered all maintained offline test modules. `test_local_model.py`
is a manual Ollama probe. The Python copies under
`evidence/freeway_20261008/run_source/` are archived provenance.

Running `python -m unittest discover -s tests -p test_freeway_smoke.py` under
the standard Python runtime reproduced one existing provenance failure
(6 of 7 passed). The equality check detected NumPy 2.5.3 versus the fixture's
2.2.6. Repeating with the historical environment passed all seven. The fixture
and test remain unchanged.

The [documented verification command](testing.md#run-every-offline-suite)
reran all 365 tests after the change. Each suite matched its baseline count,
with zero failures, errors, or skips. The workflow parsed and pins both
interpreters. The [first hosted run](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/actions/runs/48369650154/job/148538049575)
passed the standard suites but failed one smoke provenance assertion. Its macOS
runner replaced the Python 3.13.5 installation when setting up 3.13.2. The
workflow now runs each suite while its pinned interpreter is active.
CI uses NumPy 2.5.3 from the full lock. This phase uses existing test-selected seeds and
fixtures. It adds no research configuration and allows local offline CPU work
only. It stops after verifying discovery parity, results, and the code and
evidence diff. Live Ollama or vLLM inference, external DTF services, pod
lifecycle beyond fakes, and interactive graphics on real displays were outside
this check. Model calls and paid API spend were zero.

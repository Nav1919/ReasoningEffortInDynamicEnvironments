# Offline regression validation

Phase 2D checks whether regressions can protect published research behavior without changing implementation. Baseline commit `b76df59255c757ad065d8907e8cc61397d05d796`. The combined validation checkout applied the five independent testing PRs to that same revision. Fixtures use the existing pinned simulator, saved evidence, and mocked providers. The compute allowance was local offline CPU time. The stop condition was a full passing suite, an exact source AST comparison, and unchanged evidence hashes.

## Tests

| Offline suite | Baseline passed | With new tests passed |
|---|---:|---:|
| Root Freeway and offline audits | 85 | 91 |
| Decision models, setup, and verifier | 163 | 171 |
| Observation-age and CPU baselines | 12 | 24 |
| Worksheets | 21 | 21 |
| Anticipatory reasoning | 37 | 51 |
| Diagnose-then-Fix | 24 | 32 |
| Frozen efficient-reasoning baselines | 16 | 17 |
| Historical smoke | 7 | 7 |
| **Total** | **365** | **414** |

All suites passed with zero failures, errors, or skips. The new PRs add 49 tests. During development an anticipatory reporting fixture failed because an arbitrary prefix of the bank contained no hazard. The test was corrected to select explicit saved goal and hazard boards, and the whole suite passed afterward.

## Coverage

Coverage.py 7.18.0 measured branch coverage with the eight suites run separately and their results combined. Both measurements cover the same 95 maintained Python implementation paths. Archived source, test modules, and shell and workflow files are excluded. Independent child processes launched by tests were not instrumented, so the percentages do not capture every end-to-end operation. Live inference, external services, and interactive graphics were outside the run.

| Python implementation | Baseline lines | After lines | Baseline branches | After branches |
|---|---:|---:|---:|---:|
| All measured source | 69.28% (5,875/8,480) | 77.69% (6,588/8,480) | 63.91% (1,792/2,804) | 71.36% (2,001/2,804) |
| `diagnose_freeway.py` | 0.00% (0/42) | 97.62% (41/42) | 0.00% (0/10) | 90.00% (9/10) |
| `run_scripted_freeway.py` | 0.00% (0/36) | 88.89% (32/36) | 0.00% (0/6) | 50.00% (3/6) |
| `run_model_freeway.py` | 19.75% (31/157) | 87.90% (138/157) | 15.00% (6/40) | 77.50% (31/40) |
| `age_study/build_snapshots.py` | 13.04% (9/69) | 69.57% (48/69) | 3.12% (1/32) | 78.12% (25/32) |
| `age_study/collect_calls.py` | 70.31% (206/293) | 87.71% (257/293) | 51.25% (41/80) | 70.00% (56/80) |
| `age_study/replay.py` | 31.25% (25/80) | 62.50% (50/80) | 15.38% (4/26) | 53.85% (14/26) |
| `age_study/cpu_baselines.py` | 36.21% (84/232) | 56.47% (131/232) | 21.11% (19/90) | 43.33% (39/90) |
| `age_study/cpu_baselines_summary.py` | 25.50% (38/149) | 37.58% (56/149) | 19.57% (9/46) | 39.13% (18/46) |
| `anticipate/make_snapshots.py` | 29.82% (17/57) | 96.49% (55/57) | 10.00% (2/20) | 90.00% (18/20) |
| `anticipate/analysis/summarize_final.py` | 0.00% (0/58) | 98.28% (57/58) | 0.00% (0/14) | 92.86% (13/14) |
| `dtf/bootstrap.py` | 100.00% (16/16) | 100.00% (16/16) | 100.00% (2/2) | 100.00% (2/2) |
| `dtf/clients.py` | 84.21% (64/76) | 93.42% (71/76) | 50.00% (4/8) | 62.50% (5/8) |
| `scripts/verify_offline.py` | 67.57% (50/74) | 94.59% (70/74) | 41.67% (10/24) | 83.33% (20/24) |

## Documentation and review

Reviewed 98 source or infrastructure files and 40 test or test-support files. 130 files received in-file documentation. The remaining eight are protected by source fingerprints and have [companion documentation](source-documentation.md). All Python ASTs match the base. Two existing test files gained cases and eight test files are new. They are reviewed in the testing PRs.

- [#72](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/72) protects runner logging, fallback, and deterministic replay. It adds six tests.
- [#73](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/73) adds twelve tests. In particular, it checks the full update-rate grid and tokenizer preload before parallel interrupt dispatch from [#64](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/64).
- [#74](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/74) adds fifteen tests for repair-study accounting, setup, and offline discovery.
- [#75](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75) adds fourteen tests for snapshot export, reports, headless plots, and replay.
- [#76](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/76) adds two tests for malformed model replies and refusal to resume after a changed source fingerprint.

The [source and test matrix](source-documentation.md) links individual files and records remaining gaps. No live model calls or paid API calls were made. AI assistance was used for documentation, tests, and verification.

GitHub verified the follow-up testing links on implementation PRs #33, #39,
#57, #59, #62, #63, #64, #66, #67, #68, and #69. PR #70's description had
changed since the reviewed version, so its body was left alone. The matrix
still links the verifier's new tests to PR #74.

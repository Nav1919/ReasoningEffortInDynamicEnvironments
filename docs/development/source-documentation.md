# Source documentation and test traceability

The matrix covers every maintained Python, shell, and workflow file at the Phase 2C base. Comment headers preserve module docstrings and help output. Eight byte-fingerprinted files are documented in the companion sections below and in the frozen-baseline README. Archived source snapshots retain their original bytes.

Testing links identify the PRs that added or updated the corresponding tests. A gap can indicate missing direct coverage even when a broader suite exercises the module. Tests listed on a test-file row identify the implementation or fixtures it validates.

## Fingerprinted scenario generator

`freeway_scenarios.py` builds and replays deterministic Freeway scenario banks. Run `python freeway_scenarios.py --help` for the supported generation and verification commands. Generation consumes seed selectors and an exploration horizon and writes a JSON manifest with action prefixes and simulator-derived labels. Verification requires the pinned simulator and checks reconstructed states and labels. The manifest records the generator’s own SHA-256, so this documentation lives beside the code rather than changing future manifests. The scenario suite checks deterministic generation, replay, and an independent label oracle. [Scenario tests](../../test_freeway_scenarios.py) · [PR #38](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/38)

## Core Freeway and root checks

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`diagnose_freeway.py`](../../diagnose_freeway.py) | Header | Gap: no direct offline diagnostic or service-failure tests | — |
| [`evaluation_audit.py`](../../evaluation_audit.py) | Header | [`test_evaluation_audit.py`](../../test_evaluation_audit.py) | [#45](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/45) |
| [`experiment_manifest.py`](../../experiment_manifest.py) | Header | [`test_experiment_manifest.py`](../../test_experiment_manifest.py) | [#46](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/46) |
| [`freeway_observations.py`](../../freeway_observations.py) | Header | [`test_freeway_observations.py`](../../test_freeway_observations.py) | [#50](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/50) |
| [`freeway_scenarios.py`](../../freeway_scenarios.py) | Companion header | [`test_freeway_scenarios.py`](../../test_freeway_scenarios.py) | [#38](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/38) |
| [`freeway_study.py`](../../freeway_study.py) | Header | [`test_freeway_study.py`](../../test_freeway_study.py) · [`test_reproducibility.py`](../../test_reproducibility.py) · [`test_evidence_integrity.py`](../../test_evidence_integrity.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`freshness_audit.py`](../../freshness_audit.py) | Header | [`test_freshness_audit.py`](../../test_freshness_audit.py) | [#42](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/42) |
| [`observation_history.py`](../../observation_history.py) | Header | [`test_observation_history.py`](../../test_observation_history.py) | [#44](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/44) |
| [`paired_comparison.py`](../../paired_comparison.py) | Header | [`test_paired_comparison.py`](../../test_paired_comparison.py) | [#43](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/43) |
| [`replay_freeway.py`](../../replay_freeway.py) | Header | [`test_reproducibility.py`](../../test_reproducibility.py) · [`test_evidence_integrity.py`](../../test_evidence_integrity.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`routing_rules.py`](../../routing_rules.py) | Header | [`test_routing_rules.py`](../../test_routing_rules.py) | [#47](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/47) |
| [`run_model_freeway.py`](../../run_model_freeway.py) | Header | [`test_model_freeway.py`](../../test_model_freeway.py) · [`test_freeway_study.py`](../../test_freeway_study.py) · [`test_reproducibility.py`](../../test_reproducibility.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`run_scripted_freeway.py`](../../run_scripted_freeway.py) | Header | Gap: no direct automated entry-point test | — |
| [`test_evaluation_audit.py`](../../test_evaluation_audit.py) | Header | [`evaluation_audit.py`](../../evaluation_audit.py) | [#45](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/45) |
| [`test_evidence_integrity.py`](../../test_evidence_integrity.py) | Header | [`replay_freeway.py`](../../replay_freeway.py) · [`freeway_study.py`](../../freeway_study.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`test_experiment_manifest.py`](../../test_experiment_manifest.py) | Header | [`experiment_manifest.py`](../../experiment_manifest.py) | [#46](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/46) |
| [`test_freeway_observations.py`](../../test_freeway_observations.py) | Header | [`freeway_observations.py`](../../freeway_observations.py) | [#50](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/50) |
| [`test_freeway_scenarios.py`](../../test_freeway_scenarios.py) | Header | [`freeway_scenarios.py`](../../freeway_scenarios.py) | [#38](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/38) |
| [`test_freeway_study.py`](../../test_freeway_study.py) | Header | [`freeway_study.py`](../../freeway_study.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`test_freshness_audit.py`](../../test_freshness_audit.py) | Header | [`freshness_audit.py`](../../freshness_audit.py) | [#42](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/42) |
| [`test_local_model.py`](../../test_local_model.py) | Header | Gap: no offline test for this live probe | — |
| [`test_model_freeway.py`](../../test_model_freeway.py) | Header | [`run_model_freeway.py`](../../run_model_freeway.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`test_observation_history.py`](../../test_observation_history.py) | Header | [`observation_history.py`](../../observation_history.py) | [#44](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/44) |
| [`test_paired_comparison.py`](../../test_paired_comparison.py) | Header | [`paired_comparison.py`](../../paired_comparison.py) | [#43](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/43) |
| [`test_reproducibility.py`](../../test_reproducibility.py) | Header | [`replay_freeway.py`](../../replay_freeway.py) · [`freeway_study.py`](../../freeway_study.py) | [#33](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/33) |
| [`test_routing_rules.py`](../../test_routing_rules.py) | Header | [`routing_rules.py`](../../routing_rules.py) | [#47](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/47) |

## Decision model and general tests

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`decision_model_experiments/__init__.py`](../../decision_model_experiments/__init__.py) | Header | [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40) |
| [`decision_model_experiments/actor_agent.py`](../../decision_model_experiments/actor_agent.py) | Header | [`tests/test_actor_agent.py`](../../tests/test_actor_agent.py) · [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#57](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57) |
| [`decision_model_experiments/advisor_agent.py`](../../decision_model_experiments/advisor_agent.py) | Header | [`tests/test_advisor_agent.py`](../../tests/test_advisor_agent.py) · [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58), [#61](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61) |
| [`decision_model_experiments/domain_knowledge.py`](../../decision_model_experiments/domain_knowledge.py) | Header | [`tests/test_domain_knowledge.py`](../../tests/test_domain_knowledge.py) · [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58) |
| [`decision_model_experiments/experiment_runner.py`](../../decision_model_experiments/experiment_runner.py) | Header | [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) · [`tests/test_decision_replay.py`](../../tests/test_decision_replay.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54), [#61](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61) |
| [`decision_model_experiments/generic_advisor_agent.py`](../../decision_model_experiments/generic_advisor_agent.py) | Header | [`tests/test_generic_advisor_agent.py`](../../tests/test_generic_advisor_agent.py) · [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58) |
| [`decision_model_experiments/hardcoded_reasoning_experiment.py`](../../decision_model_experiments/hardcoded_reasoning_experiment.py) | Header | [`tests/test_hardcoded_reasoning_experiment.py`](../../tests/test_hardcoded_reasoning_experiment.py) | [#60](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/60) |
| [`decision_model_experiments/models.py`](../../decision_model_experiments/models.py) | Header | [`tests/test_decision_models.py`](../../tests/test_decision_models.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#57](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57), [#59](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59) |
| [`decision_model_experiments/observer_agent.py`](../../decision_model_experiments/observer_agent.py) | Header | [`tests/test_observer_agent.py`](../../tests/test_observer_agent.py) · [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54) |
| [`decision_model_experiments/reasoning_actor_agent.py`](../../decision_model_experiments/reasoning_actor_agent.py) | Header | [`tests/test_reasoning_actor_agent.py`](../../tests/test_reasoning_actor_agent.py) · [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | [#59](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59), [#61](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61) |
| [`decision_model_experiments/replay.py`](../../decision_model_experiments/replay.py) | Header | [`tests/test_decision_replay.py`](../../tests/test_decision_replay.py) | [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54) |
| [`decision_model_experiments/replay_gui.py`](../../decision_model_experiments/replay_gui.py) | Header | [`tests/test_decision_replay.py`](../../tests/test_decision_replay.py) | [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54) |
| [`decision_model_experiments/run_experiment_suite.py`](../../decision_model_experiments/run_experiment_suite.py) | Header | [`tests/test_run_experiment_suite.py`](../../tests/test_run_experiment_suite.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58), [#59](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59) |
| [`tests/test_actor_agent.py`](../../tests/test_actor_agent.py) | Header | [`decision_model_experiments/actor_agent.py`](../../decision_model_experiments/actor_agent.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#57](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57) |
| [`tests/test_advisor_agent.py`](../../tests/test_advisor_agent.py) | Header | [`decision_model_experiments/advisor_agent.py`](../../decision_model_experiments/advisor_agent.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58), [#61](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61) |
| [`tests/test_decision_models.py`](../../tests/test_decision_models.py) | Header | [`decision_model_experiments/models.py`](../../decision_model_experiments/models.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#57](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57), [#59](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59) |
| [`tests/test_decision_replay.py`](../../tests/test_decision_replay.py) | Header | [`decision_model_experiments/replay.py`](../../decision_model_experiments/replay.py) | [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54) |
| [`tests/test_domain_knowledge.py`](../../tests/test_domain_knowledge.py) | Header | [`decision_model_experiments/domain_knowledge.py`](../../decision_model_experiments/domain_knowledge.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58) |
| [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | Header | See header for verification scope | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) | Header | [`decision_model_experiments/experiment_runner.py`](../../decision_model_experiments/experiment_runner.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54), [#61](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61) |
| [`tests/test_freeway_smoke.py`](../../tests/test_freeway_smoke.py) | Header | [`scripts/freeway_smoke.py`](../../scripts/freeway_smoke.py) | [#37](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/37) |
| [`tests/test_generic_advisor_agent.py`](../../tests/test_generic_advisor_agent.py) | Header | [`decision_model_experiments/generic_advisor_agent.py`](../../decision_model_experiments/generic_advisor_agent.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58) |
| [`tests/test_hardcoded_reasoning_experiment.py`](../../tests/test_hardcoded_reasoning_experiment.py) | Header | [`decision_model_experiments/hardcoded_reasoning_experiment.py`](../../decision_model_experiments/hardcoded_reasoning_experiment.py) | [#60](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/60) |
| [`tests/test_observer_agent.py`](../../tests/test_observer_agent.py) | Header | [`decision_model_experiments/observer_agent.py`](../../decision_model_experiments/observer_agent.py) | [#40](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40), [#54](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54) |
| [`tests/test_reasoning_actor_agent.py`](../../tests/test_reasoning_actor_agent.py) | Header | [`decision_model_experiments/reasoning_actor_agent.py`](../../decision_model_experiments/reasoning_actor_agent.py) | [#59](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59), [#61](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61) |
| [`tests/test_run_experiment_suite.py`](../../tests/test_run_experiment_suite.py) | Header | [`decision_model_experiments/run_experiment_suite.py`](../../decision_model_experiments/run_experiment_suite.py) | [#58](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58), [#59](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59) |

## Observation-age study and worksheets

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`age_study/__init__.py`](../../age_study/__init__.py) | Header | Package marker or reserved module | — |
| [`age_study/analyze.py`](../../age_study/analyze.py) | Header | Gap: selector split isolation, paired estimates, and deterministic summaries | — |
| [`age_study/build_snapshots.py`](../../age_study/build_snapshots.py) | Header | Gap: small-bank determinism, cross-split isolation, and deduplication | — |
| [`age_study/collect_calls.py`](../../age_study/collect_calls.py) | Header | [`age_study/tests/test_age_study.py`](../../age_study/tests/test_age_study.py) · [`age_study/worksheet/tests/test_thinking_budget.py`](../../age_study/worksheet/tests/test_thinking_budget.py) · [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) · Gap: paired and interruption orchestration, worker retries, and the historical tokenizer-loading change | [#62](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62), [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66), [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`age_study/common.py`](../../age_study/common.py) | Header | [`age_study/tests/test_age_study.py`](../../age_study/tests/test_age_study.py) · Gap: dedicated coverage for the historical update-rate rescaling | [#62](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62) |
| [`age_study/cpu_baselines.py`](../../age_study/cpu_baselines.py) | Header | [`age_study/tests/test_cpu_baselines.py`](../../age_study/tests/test_cpu_baselines.py) · Gap: pilot budget selection, timeout/deadline enforcement, and served-model identity | [#68](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68) |
| [`age_study/cpu_baselines_summary.py`](../../age_study/cpu_baselines_summary.py) | Header | [`age_study/tests/test_cpu_baselines.py`](../../age_study/tests/test_cpu_baselines.py) · Gap: damaged replay rejection and full offline figure/table regeneration | [#68](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68) |
| [`age_study/demo.py`](../../age_study/demo.py) | Header | Gap: selection and missing-data CLI behavior | — |
| [`age_study/replay.py`](../../age_study/replay.py) | Header | [`age_study/tests/test_age_study.py`](../../age_study/tests/test_age_study.py) · Gap: full condition-grid and explicit common-end assertions | [#62](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62) |
| [`age_study/stub_calls.py`](../../age_study/stub_calls.py) | Header | Gap: deterministic generation and propagation of the synthetic marker | — |
| [`age_study/tests/__init__.py`](../../age_study/tests/__init__.py) | Header | Package marker or reserved module | — |
| [`age_study/tests/test_age_study.py`](../../age_study/tests/test_age_study.py) | Header | [`age_study/common.py`](../../age_study/common.py) · [`age_study/collect_calls.py`](../../age_study/collect_calls.py) · [`age_study/replay.py`](../../age_study/replay.py) | [#62](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62) |
| [`age_study/tests/test_cpu_baselines.py`](../../age_study/tests/test_cpu_baselines.py) | Header | [`age_study/cpu_baselines.py`](../../age_study/cpu_baselines.py) · [`age_study/cpu_baselines_summary.py`](../../age_study/cpu_baselines_summary.py) | [#68](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68) |
| [`age_study/worksheet/__init__.py`](../../age_study/worksheet/__init__.py) | Header | Package marker or reserved module | — |
| [`age_study/worksheet/answer_key.py`](../../age_study/worksheet/answer_key.py) | Header | [`age_study/worksheet/tests/test_answer_key.py`](../../age_study/worksheet/tests/test_answer_key.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65) |
| [`age_study/worksheet/check_answer_key.py`](../../age_study/worksheet/check_answer_key.py) | Header | [`age_study/worksheet/tests/test_answer_key.py`](../../age_study/worksheet/tests/test_answer_key.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65) |
| [`age_study/worksheet/config.py`](../../age_study/worksheet/config.py) | Header | [`age_study/worksheet/tests/test_thinking_budget.py`](../../age_study/worksheet/tests/test_thinking_budget.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66), [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`age_study/worksheet/examples.py`](../../age_study/worksheet/examples.py) | Header | [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`age_study/worksheet/grade.py`](../../age_study/worksheet/grade.py) | Header | [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`age_study/worksheet/parse.py`](../../age_study/worksheet/parse.py) | Header | [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`age_study/worksheet/prompts.py`](../../age_study/worksheet/prompts.py) | Header | [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) · [`age_study/worksheet/tests/test_thinking_budget.py`](../../age_study/worksheet/tests/test_thinking_budget.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66), [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`age_study/worksheet/smoke_test.py`](../../age_study/worksheet/smoke_test.py) | Header | [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`age_study/worksheet/summary.py`](../../age_study/worksheet/summary.py) | Header | [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) · Gap: direct mixed-status and absent-usage aggregation assertions | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`age_study/worksheet/tests/test_answer_key.py`](../../age_study/worksheet/tests/test_answer_key.py) | Header | [`age_study/worksheet/answer_key.py`](../../age_study/worksheet/answer_key.py) · [`age_study/worksheet/check_answer_key.py`](../../age_study/worksheet/check_answer_key.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65) |
| [`age_study/worksheet/tests/test_thinking_budget.py`](../../age_study/worksheet/tests/test_thinking_budget.py) | Header | [`age_study/collect_calls.py`](../../age_study/collect_calls.py) · [`age_study/worksheet/config.py`](../../age_study/worksheet/config.py) · [`dtf/clients.py`](../../dtf/clients.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66), [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`age_study/worksheet/tests/test_worksheet_experiment.py`](../../age_study/worksheet/tests/test_worksheet_experiment.py) | Header | [`age_study/worksheet/examples.py`](../../age_study/worksheet/examples.py) · [`age_study/worksheet/parse.py`](../../age_study/worksheet/parse.py) · [`age_study/worksheet/grade.py`](../../age_study/worksheet/grade.py) · [`age_study/worksheet/prompts.py`](../../age_study/worksheet/prompts.py) · [`age_study/worksheet/smoke_test.py`](../../age_study/worksheet/smoke_test.py) · [`age_study/worksheet/summary.py`](../../age_study/worksheet/summary.py) · [`age_study/collect_calls.py`](../../age_study/collect_calls.py) | [#65](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65), [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |

## Anticipatory reasoning

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`anticipate/__init__.py`](../../anticipate/__init__.py) | Header | Package marker or reserved module | — |
| [`anticipate/analysis/__init__.py`](../../anticipate/analysis/__init__.py) | Header | Package marker or reserved module | — |
| [`anticipate/analysis/motivation_deadline.py`](../../anticipate/analysis/motivation_deadline.py) | Header | Gap: deadline optimality, missing-pair accounting, and a headless figure smoke | — |
| [`anticipate/analysis/plot_final.py`](../../anticipate/analysis/plot_final.py) | Header | Gap: headless plotting from a small aggregate fixture | — |
| [`anticipate/analysis/summarize_final.py`](../../anticipate/analysis/summarize_final.py) | Header | Gap: aggregation, missing-pair handling, and deterministic bootstrap output | — |
| [`anticipate/check_forecast.py`](../../anticipate/check_forecast.py) | Header | [`anticipate/tests/test_forecast.py`](../../anticipate/tests/test_forecast.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/check_planner.py`](../../anticipate/check_planner.py) | Header | [`anticipate/tests/test_planner.py`](../../anticipate/tests/test_planner.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/check_reflex.py`](../../anticipate/check_reflex.py) | Header | [`anticipate/tests/test_reflex.py`](../../anticipate/tests/test_reflex.py) · Gap: direct aggregation, mismatch reporting, and command exit status | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/conditions.py`](../../anticipate/conditions.py) | Header | [`anticipate/tests/test_experiment.py`](../../anticipate/tests/test_experiment.py) · Gap: direct simulator-search choice and provider-error assertions | [#69](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69) |
| [`anticipate/forecast.py`](../../anticipate/forecast.py) | Header | [`anticipate/tests/test_forecast.py`](../../anticipate/tests/test_forecast.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/make_snapshots.py`](../../anticipate/make_snapshots.py) | Header | Gap: seed-map validation, existing-output refusal, and atomic manifest creation | — |
| [`anticipate/planner.py`](../../anticipate/planner.py) | Header | [`anticipate/tests/test_planner.py`](../../anticipate/tests/test_planner.py) · [`anticipate/tests/test_experiment.py`](../../anticipate/tests/test_experiment.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67), [#69](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69) |
| [`anticipate/play.py`](../../anticipate/play.py) | Header | [`anticipate/tests/test_experiment.py`](../../anticipate/tests/test_experiment.py) | [#69](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69) |
| [`anticipate/reflex.py`](../../anticipate/reflex.py) | Header | [`anticipate/tests/test_reflex.py`](../../anticipate/tests/test_reflex.py) · [`anticipate/tests/test_experiment.py`](../../anticipate/tests/test_experiment.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67), [#69](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69) |
| [`anticipate/run_experiment.py`](../../anticipate/run_experiment.py) | Header | [`anticipate/tests/test_experiment.py`](../../anticipate/tests/test_experiment.py) | [#69](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69) |
| [`anticipate/tests/test_experiment.py`](../../anticipate/tests/test_experiment.py) | Header | [`anticipate/conditions.py`](../../anticipate/conditions.py) · [`anticipate/planner.py`](../../anticipate/planner.py) · [`anticipate/play.py`](../../anticipate/play.py) · [`anticipate/reflex.py`](../../anticipate/reflex.py) · [`anticipate/run_experiment.py`](../../anticipate/run_experiment.py) | [#69](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69) |
| [`anticipate/tests/test_forecast.py`](../../anticipate/tests/test_forecast.py) | Header | [`anticipate/forecast.py`](../../anticipate/forecast.py) · [`anticipate/check_forecast.py`](../../anticipate/check_forecast.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/tests/test_planner.py`](../../anticipate/tests/test_planner.py) | Header | [`anticipate/planner.py`](../../anticipate/planner.py) · [`anticipate/check_planner.py`](../../anticipate/check_planner.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/tests/test_reflex.py`](../../anticipate/tests/test_reflex.py) | Header | [`anticipate/reflex.py`](../../anticipate/reflex.py) | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |
| [`anticipate/video/replay_freeway.py`](../../anticipate/video/replay_freeway.py) | Header | Gap: corrupt-trace rejection and a small headless rendering smoke | — |
| [`anticipate/visualize.py`](../../anticipate/visualize.py) | Header | [`anticipate/tests/test_forecast.py`](../../anticipate/tests/test_forecast.py) · [`anticipate/tests/test_reflex.py`](../../anticipate/tests/test_reflex.py) · Gap: direct PNG output and missing-snapshot handling | [#67](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67) |

## Diagnose-then-Fix

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`dtf/__init__.py`](../../dtf/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/__main__.py`](../../dtf/__main__.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/bank/__init__.py`](../../dtf/bank/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/boards.py`](../../dtf/boards.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/bootstrap.py`](../../dtf/bootstrap.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/clients.py`](../../dtf/clients.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) · [`dtf/tests/test_runtime.py`](../../dtf/tests/test_runtime.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/diagnoser/__init__.py`](../../dtf/diagnoser/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/dry_run.py`](../../dtf/dry_run.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) · [`dtf/tests/test_runtime.py`](../../dtf/tests/test_runtime.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/eval/__init__.py`](../../dtf/eval/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/fixers.py`](../../dtf/fixers.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/fixes.py`](../../dtf/fixes.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/loop.py`](../../dtf/loop.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/probes/__init__.py`](../../dtf/probes/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/probes/decide.py`](../../dtf/probes/decide.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/probes/forecast.py`](../../dtf/probes/forecast.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/probes/reading.py`](../../dtf/probes/reading.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) · [`dtf/tests/test_runtime.py`](../../dtf/tests/test_runtime.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/probes/timing.py`](../../dtf/probes/timing.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/render/__init__.py`](../../dtf/render/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/repairs/__init__.py`](../../dtf/repairs/__init__.py) | Header | [`tests/test_dtf_layout.py`](../../tests/test_dtf_layout.py) | [#56](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/56) |
| [`dtf/report.py`](../../dtf/report.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/run_all.sh`](../../dtf/run_all.sh) | Header | [`dtf/tests/test_runtime.py`](../../dtf/tests/test_runtime.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/runtime.py`](../../dtf/runtime.py) | Header | [`dtf/tests/test_runtime.py`](../../dtf/tests/test_runtime.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/tests/fake.py`](../../dtf/tests/fake.py) | Header | [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/tests/test_dtf.py`](../../dtf/tests/test_dtf.py) | Header | See header for verification scope | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |
| [`dtf/tests/test_runtime.py`](../../dtf/tests/test_runtime.py) | Header | See header for verification scope | [#66](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66) |

## Frozen efficient-reasoning baselines

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`train_efficient_reasoning/__init__.py`](../../train_efficient_reasoning/__init__.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/actor.py`](../../train_efficient_reasoning/actor.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/advisor.py`](../../train_efficient_reasoning/advisor.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/create_plots.py`](../../train_efficient_reasoning/create_plots.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/models.py`](../../train_efficient_reasoning/models.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | Package marker or reserved module | — |
| [`train_efficient_reasoning/run_baselines.py`](../../train_efficient_reasoning/run_baselines.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/run_single_experiment.py`](../../train_efficient_reasoning/run_single_experiment.py) | [Companion header](../../train_efficient_reasoning/README.md#byte-fingerprinted-implementation-files) | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/tests/__init__.py`](../../train_efficient_reasoning/tests/__init__.py) | Header | [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/tests/test_baselines.py`](../../train_efficient_reasoning/tests/test_baselines.py) | Header | See header for verification scope | [#63](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63) |
| [`train_efficient_reasoning/train/train.py`](../../train_efficient_reasoning/train/train.py) | Header | Package marker or reserved module | — |

## Setup, verification, and CI

| File | Documentation | Implementation or test relationship | Test or verification PR |
|---|---|---|---|
| [`.github/workflows/offline-tests.yml`](../../.github/workflows/offline-tests.yml) | Header | [`scripts/verify_offline.py`](../../scripts/verify_offline.py) | [#70](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/70) |
| [`scripts/freeway_smoke.py`](../../scripts/freeway_smoke.py) | Header | [`tests/test_freeway_smoke.py`](../../tests/test_freeway_smoke.py) | [#37](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/37) |
| [`scripts/verify_offline.py`](../../scripts/verify_offline.py) | Header | Gap: direct empty-discovery and failure-exit checks | [#70](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/70) |
| [`setup.sh`](../../setup.sh) | Header | Gap: clone and origin validation | — |


## Phase 2D backlog

- Core Freeway: add fake-transport coverage for the live diagnostic and manual probe, and a deterministic CLI and output contract test for the always-advance runner. Extend the async runner tests for pending, late, and shutdown decisions.
- Observation age: use synthetic fixtures for selector split isolation, paired summary denominators, snapshot deduplication, and paired-call failures. Add regressions for the historical rate and tokenizer changes in PR #64. The optional analysis CLI also needs its scikit-learn dependency verified in a clean environment.
- CPU baselines: cover pilot selection, the deadline and served-model checks, damaged replay, and table and figure regeneration.
- Anticipatory reasoning: cover invalid seed maps, atomic snapshot creation, missing comparison pairs, and headless replay and plot generation.
- Diagnose-then-Fix: exercise bootstrap boundaries, malformed provider replies, timeouts, and mixed cache estimates directly.
- Infrastructure: exercise setup against a fake Git executable and verify that the suite runner reports missing discovery and propagates failure. Keep live provider and pod checks separate from offline fakes.

## Validation for this change

The hypothesis was that source comments and companion documentation could improve traceability without changing the executed code, CLI help, or recorded inputs. The acceptance checks used the existing seed and fixture manifests, with local offline CPU work only.

- All maintained Python ASTs matched the base exactly, including every existing docstring. Eight provenance-sensitive files matched byte-for-byte.
- Bash syntax checks passed and the CI YAML parsed to the same data. Historical evidence, source snapshots, and published outputs were unchanged.
- Run `python scripts/verify_offline.py` with the standard and [historical smoke environments](../testing.md#run-every-offline-suite). All 365 tests passed across eight suites, with zero skips or failures.
- No live inference, deployment, or paid API calls were used.

| Local suite | Passed |
|---|---:|
| Root Freeway and offline audits | 85 |
| Decision models and general tests | 163 |
| Observation age | 12 |
| Worksheets | 21 |
| Anticipatory reasoning | 37 |
| Diagnose-then-Fix | 24 |
| Frozen efficient-reasoning baselines | 16 |
| Historical smoke | 7 |
| **Total** | **365** |

The historical smoke suite used Python 3.13.5, NumPy 2.2.6, pygame 2.6.1,
and pinned RealtimeGym source. All other suites used the full local
Python 3.13.2 runtime with the plotting dependencies available. Fifteen
observation-age and anticipatory CLI help outputs matched the base
byte-for-byte. The analysis module’s help still requires scikit-learn,
which was absent in both local checkouts.

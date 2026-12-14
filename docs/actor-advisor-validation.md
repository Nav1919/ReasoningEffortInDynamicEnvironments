# Actor–advisor and submission audit — December 14, 2026

The saved five-map results are internally consistent and replayable. This PR
publishes the previously ignored raw sweep and adds an offline analysis,
explanatory figure and report handoff. It does not train a model or change the
fingerprinted live-runner modules. Human review and manual merge are required.

## Task contract

Hypothesis: the amount of advice available per action may affect performance,
without assuming monotonic improvement. Inputs are the saved December 5
`baselines_8b_run01` manifest, its 30 trajectories and published plotting rows.
Acceptance is complete 6×5 coverage, replay-checked metrics, exact published-row
agreement, distinct treatment of illustrative episodes, runnable documented
entry points, and explicit code/evidence/report versions. Dependencies are the
installed pinned simulator and standard Python dependencies. Compute allowance
is local CPU analysis/tests only: no model requests, GPU jobs, training,
downloads, paid APIs or held-out tuning. Stop after those checks and a draft PR.
All existing failed/partial logs remain untouched. Assistance: OpenAI Codex.

## Results and evidence

[Six-row table, raw logs and figure](../train_efficient_reasoning/evidence/actor_advisor_30/README.md)
· [CSV](../train_efficient_reasoning/evidence/actor_advisor_30/analysis/by_reveal_rate.csv)
· [Exact analysis record](../train_efficient_reasoning/evidence/actor_advisor_30/analysis/analysis.json)
· [Single-episode examples](../decision_model_experiments/evidence/illustrations/README.md)

All 30 episode files are byte-identical to the original compressed files. All
30 replay checks passed, and all 30 regenerated rows exactly match the existing
`train_efficient_reasoning/figures/baselines_8b_run01/plot_data.json`. Crossings
total 11/30. The table uses all five maps per rate, including timeouts; it does
not conflate a finished episode with a crossing. Reward is `100 - turns`, with
100-turn timeout reward 0. Crashes are checked against simulator transitions.
The candidate prompt reward `3*(100-t)+y_max-2*collisions` is a different metric
and is not silently substituted for the plotted reward.

The highest observed mean reward is 38.6 at 64 words/turn. Crossing count is
also 3/5 at 128 and 256; mean crashes are slightly lower at 256 (24.4 versus
25.4). One episode per map/rate on five development maps cannot establish an
optimum, a causal mechanism, statistical significance or generalization.
The figure selects the first map crossing at 64 but not 8 (selector 1). It
shows availability, actions, crashes and advice-board age; model generations
differ between the two traces. The actor sees current state while the advice
can be old. Model wall time does not advance this discrete environment, so
“waiting for all advice costs time” is not an experimentally isolated mechanism.

## Provenance limits

The sweep records the advisor template hash
`335d479b24e09d9d4cceea9f66ddecd6241cdb0b65aa6cb93bc3ec91d02a25d1`,
while today's frozen module reports
`07ae3119e1ba039f88c18680f57aa7aa6ac5129e03d43c376f0e10f45417491b`.
Historical metrics are validated against their saved manifest and exact prompts.
Six recovered per-file sources match all manifest source fingerprints, but no
single available Git commit matches the whole set. These assembled snapshots
are labeled as such. The current main-based replay code is verified; fresh
inference equivalence and resuming the historical batch are not claimed.
[Per-file source audit](../train_efficient_reasoning/evidence/actor_advisor_30/validation/generation-source-audit.json).

The Nimble demonstration's 100-turn timeout and 13-turn crossing replayed,
but the logged advisor is `qwen3:4b-q4_K_M`; `nimble` has no saved digest or
parameter count. The repository report source's “Nimble-9B / Qwen3-8B” model
attribution is therefore unverified by these files. The 100-turn/24-crash
Qwen3-8B example and the separate 14-turn/0-crash thinking-on reference also
replayed. Manually rewritten advice was constructed around that successful
reference and stopped on first mismatch. A final 128-word rewrite matched
14 moves, but a prior version failed at turn 8. These are illustrative ceiling
checks, not a controlled rewrite intervention or new held-out evaluation.
Successful and failed variants are archived separately from the sweep.

## Branch and submission audit

The remote URL under `shohinirheasarkar` redirects to the canonical public
`Nav1919/ReasoningEffortInDynamicEnvironments` repository. Refs were refreshed
with `git fetch origin` before branching from main.

| Branch | Audited revision | What a reviewer can inspect |
|---|---|---|
| main | [`3669d64cd6f65f68660fc630de9c51e967a3f6d8`](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/3669d64cd6f65f68660fc630de9c51e967a3f6d8) | Maintained runner/replay, frozen baselines, plotting data, seven standard test suites and separate smoke verifier; report page was still a checklist. |
| anticipatory-reasoning | [`7500e1a3d1fd2349d7b50f61b37750821fb4e1a2`](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/7500e1a3d1fd2349d7b50f61b37750821fb4e1a2) | Original anticipatory code, planner-check outputs and pod scripts; no frozen-baselines package, current verifier or report PDF. |
| ablation-anticipation | [`ebbf135eb1b8c988ed8381c99b4e78fe584f4982`](https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/tree/ebbf135eb1b8c988ed8381c99b4e78fe584f4982) | Report PDF/source, ablation conditions, raw ablation JSONL/manifest/summary and `docs/anticipate.md`; lacks the frozen-baselines package and main verifier. |

Main already contains integrated anticipatory core modules and later regression
checks. Unique branch commits do not by themselves mean all that code is
unmerged. However, ablation extensions/results and report files remain
branch-only, and main omits the older pod launch scripts. No cross-branch merge
was attempted. [Machine-readable inventory](../train_efficient_reasoning/evidence/actor_advisor_30/validation/branch-audit.json)
· [main versus anticipatory path changes](../train_efficient_reasoning/evidence/actor_advisor_30/validation/branch-diff.txt).

The final-run pod script writes `/workspace/freeway-final/final.jsonl`. No such
main-study raw file is in any audited Git tree: they publish only planner
checks, plus ablation results on the ablation branch. Full DTF live-run results
are also absent (`dtf/examples/fake_run/` is synthetic). This audit neither
validates those live-study totals nor claims all figures can be regenerated
from a main-only clone. An external archive would need a stable link and hashes.

## Verified testing summary

Tests used macOS with the existing Python 3.13.12 environment, NumPy 2.5.3,
pygame 2.6.1, Matplotlib 3.11.2 and the installed pinned simulator. This differs
from the earlier documented Python 3.13.2 run. Headless settings were
`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1`,
`PYTHONDONTWRITEBYTECODE=1`, and a writable temporary `MPLCONFIGDIR`.
The actual interpreter was
`/Users/akashwudali/ReasoningEffortInDynamicEnvironments/.venv/bin/python`.

| Suite | Passed / collected | Failures / errors / skips |
|---|---:|---:|
| Core | 91 / 91 | 0 / 0 / 0 |
| Decision-model | 171 / 171 | 0 / 0 / 0 |
| Observation-age | 24 / 24 | 0 / 0 / 0 |
| Worksheet | 21 / 21 | 0 / 0 / 0 |
| Anticipatory | 51 / 51 | 0 / 0 / 0 |
| Diagnose-then-Fix | 32 / 32 | 0 / 0 / 0 |
| Frozen baselines + saved analysis | 21 / 21 | 0 / 0 / 0 |
| Total standard | 411 / 411 | 0 / 0 / 0 |

Commands (from repository root, using that Python):

```sh
python scripts/verify_offline.py --standard-only
python scripts/verify_offline.py --suite frozen-baselines
python -m train_efficient_reasoning.analysis.actor_advisor --output-dir /tmp/actor-advisor-analysis
python -m decision_model_experiments.replay train_efficient_reasoning/evidence/actor_advisor_30/trajectories/seed_1_tp_64.json.gz --verify-only
python -m train_efficient_reasoning.create_plots --log-dir train_efficient_reasoning/evidence/actor_advisor_30 --output-dir /tmp/actor-advisor-original-plots
```

[Exact output](../train_efficient_reasoning/evidence/actor_advisor_30/validation/)
includes the initial 407-test baseline, the expanded 21-test frozen suite,
entry-point help and replay/plot output, and the final standard-suite run.
All recorded successful commands exited 0. The initial font-cache setup emitted
read-only cache warnings; figure generation succeeded with a writable temporary
Matplotlib configuration. No scientific test failure was suppressed.
The historical seven-test smoke suite was **not rerun**: its required Python
3.13.5 / NumPy 2.2.6 runtime was not set up. Earlier 414-test/eight-suite and
coverage records remain historical; no new coverage percentage was measured.
No new model requests, inference-quality evaluation, remote jobs or report-PDF
build were run. Original inference token counts are preserved in the manifest
and logs; this task incurred no additional inference/API cost.

## Claims checked against available files

| Claim or instruction | Disposition |
|---|---|
| Section 4.5 aggregate values | Confirmed by raw replay and exact published-row comparison; complete table added. |
| Reveal-rate causal/optimality language | Replaced by descriptive interpretation and explicit limitations in report-ready text. |
| Single-episode examples establish architecture quality | Unsupported; archived and labeled illustrative with model/protocol caveats. |
| Main README report URL pending | Fixed with the actual versioned repository PDF link. |
| `docs/final-report.md` is the completed report | Replaced checklist with an explicit PDF/source/branch handoff. |
| Baselines require merging an old agent branch / missing requirements file / `HANDOFF.md` | Stale instructions removed; standard dependency file and actual audit links supplied. |
| Report's 275 tests / 80% coverage apply to current main | Not current audit measurements; use revision-specific counts and no new coverage claim. |
| All final report raw results are published | False for the main-study raw run and full live DTF outputs in the inspected trees; documented as remaining evidence gaps. |

[Report-ready Sections 4.5 and 6–8](final-report.md#report-ready-text) reflect
these findings. The external submitted report was not accessed or modified,
per the user's clarification, so exact agreement with that copy remains
unverified. The repository PDF is version-linked, not silently replaced.

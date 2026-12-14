# Single-episode illustrations (excluded from the 30-episode sweep)

These gzip files preserve the original JSON bytes, including exact prompts,
model responses and failures. `index.json` gives original ignored paths and
uncompressed SHA-256 hashes. They were archived during the submission audit.

| Illustration | Archived files | What is supported |
|---|---|---|
| Nimble actor alone / with advice | `observation_episode_nimble_tp_50.json.gz`, `both_episode_nimble_tp_50.json.gz` | One seed-0 timeout (100 turns, 13 crashes) and one crossing (13 turns, 0 crashes). The logged actor tag is `nimble`, without a digest or parameter count. Both settings and actual advisor response identify **qwen3:4b-q4_K_M**, not Qwen3-8B. “Nimble-9B with Qwen3-8B advice” is not verified by these files. |
| Original 24-crash episode | `observer_qwen8b_thinking_off.json.gz` | One Qwen3-8B observer/actor timeout at 100 turns, 24 crashes. |
| Successful trace used to construct rewritten advice | `reasoning_actor_seed0_2.json.gz` | A separate thinking-on Qwen3-8B episode crossed in 14 turns without crashes. It is a reference trajectory, not a rewritten-advice outcome. |
| Rewritten advice ceiling check | `hardcoded_reasoning_time_pressure__*`, `hardcoded_reasoning_tp128_iter1__*`, `hardcoded_reasoning_tp128_iter2__*`, `hardcoded_reasoning_shorter_pressures__*` | The final 128-word rewrite matched all 14 reference moves; the previous 128-word version failed at turn 8. Initial 64-word advice failed at turn 4; a later 64-word version matched 14 moves while its 8-word version failed at turn 8. The initial 256-word version also matched 14. These are hand-edited, reference-conditioned examples, not independent development/test evaluations. |

The regular four episode files above passed offline simulator replay; exact
output is in [illustrations.txt](../../../train_efficient_reasoning/evidence/actor_advisor_30/validation/illustrations.txt).
The hardcoded files use a different schema and stop at the first mismatch.
Their model outputs and recorded transitions can be inspected, but are not
claimed to pass the generic replay CLI. Their summaries reference the original
local filenames; `index.json` maps those to the archived names. Full rewritten
text is saved on each step; today's hardcoded JSON may contain a later revision.

For generic replay, run from the repository root:

```sh
python -m decision_model_experiments.replay decision_model_experiments/evidence/illustrations/both_episode_nimble_tp_50.json.gz --verify-only
```

None of these examples establishes a model-size advantage, a causal rewriting
gain, statistical significance, or generalization. No training was performed.

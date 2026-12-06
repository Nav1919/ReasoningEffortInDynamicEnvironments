# Integrated Freeway development execution

This branch connects an explicit manifest to the existing wall-clock simulator,
observation history, routing/refresh, recorded local inference, replay, freshness
audit and paired analysis. It does not adopt a held-out evaluation protocol.

Hypothesis: a bounded development run can exercise these interfaces using real
model calls while retaining invalid responses, unfinished cells and all attempts.
Acceptance is source-verified replay, honest failure/coverage reports and budget
enforcement, rather than an improvement in score.

Run `python -m integrated_freeway PROTOCOL.json NEW_EMPTY_OUTPUT_DIRECTORY` in the
approved separate runner. The endpoint is restricted to the private model service.
The coding worker stays offline. Host infrastructure, credentials and execution
approval are maintained outside this repository.

The JSON protocol supplies two matched manifests, an ordered list of seed/mode
cells, reserved starts, zero inference spending, explicit token/context/clock
limits, the full installed model digest, runner revision and immutable source
references. `/sources/{runner,simulator,policies}` must contain those exact bytes.
No endpoint, shell command or unreviewed model code is accepted from a task.

The current path supports native-default Freeway-v0. Both modes share the model,
prompt, sampling, token ceiling and environment; their native `think` flag differs.
History retrieves an exact previous turn; freshness routing may request a single
new observation before inference. Adaptive settings are interface-tested but are
not mislabeled as fixed-policy comparisons or executed by the initial pilot.

`requests.jsonl` preserves each started/completed/failed call, raw responses,
timings and token counts when supplied. Warmup is recorded separately and counts
toward the request and runtime allowance. Native episode logs retain requests,
actions, invalid-response fallbacks and clock behavior, with partial checkpoints.
Every planned cell appears in `records.json`, including failed/missing cells.
Replay and freshness reports are written per episode. The evaluation-format
adapter retains development records; the held-out gate must refuse these data.

The local CPU Qwen3:8b quantization, bounded output ceiling and wall-clock runner
constitute a new development context. Do not pool them with historical 4b pilots,
the BF16 logical-clock age study or a held-out result. Development seeds may be
reused and are not unseen replicates. Existing validation/held-out starts remain
untouched. Keep the full freeze and source archives with each run.

Tests: `python -m unittest test_integrated_freeway -v`; the native replay/refresh
test requires the pinned simulator. Full root discovery additionally exercises
the existing regression suites. Synthetic tests are not experimental evidence.

Stop after the bounded pilot and leave its commit, protocol hash, real test
results, raw artifacts and limitations for human review. No automatic merge,
positive-result requirement, retry after interruption or held-out execution.

For a separately frozen local GPU protocol, `required_accelerator: nvidia-gpu`
permits at most 8192 output tokens and a 16384-token context. The recorded warmup
must show at least 90% model placement in VRAM using the served-model inventory;
available GPU hardware alone is insufficient. Failure stops the batch before
gameplay. Include hardware/runtime identity in `common_settings.execution_context`
to prevent accidental pooling with CPU records. Runtime and request deadlines
remain enforced and truncation is still an invalid action, never a rescued answer.

Implementation assisted by Codex at the owner's request. Author identity,
runtime authentication and agent provenance are recorded separately.

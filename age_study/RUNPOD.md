# Running the model calls on RunPod (≈1 hour, ≈$5–15)

Everything except this step runs on a laptop CPU. The pod only serves the model.

## 1. Pod
- GPU: 1× A100 80GB or H100 (an L40S 48GB also works). Template: **RunPod PyTorch** (CUDA 12.x).
- Container disk ≥ 60 GB (the model is ~16 GB). Expose HTTP port 8000 if you want to call it from your laptop; otherwise run the collector on the pod.

## 2. Serve Qwen3-8B with vLLM
```sh
pip install -U vllm "transformers>=4.51"
vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 16384 \
    --reasoning-parser qwen3 --gpu-memory-utilization 0.92 --seed 0
# older vLLM: use --reasoning-parser deepseek_r1
```
Wait for `Application startup complete`.

## 3. Collect (on the pod, second terminal)
```sh
git clone <repo> && cd ReasoningEffortInDynamicEnvironments    # or scp the age_study/ folder
pip install numpy pandas            # collector needs no game install: prompts are frozen in snapshots.jsonl

# PILOT first (gate check: do modes differ? fallback rate? token lengths?)
python -m age_study.collect_calls pairs --limit 20 --out age_study/data/pilot_calls.jsonl
python - <<'EOF'
import json, statistics as st
C=[json.loads(l) for l in open('age_study/data/pilot_calls.jsonl')]
for m in ('fast','deliberate'):
    x=[c for c in C if c['mode']==m]
    print(m, 'n',len(x),'fallback',sum(c['fallback'] for c in x),
          'errors',sum(bool(c['error']) for c in x),
          'median tok',st.median([c['completion_tokens'] or 0 for c in x]),
          'actions',''.join(c['executed_action'] for c in x))
EOF

# FULL run (resumable — rerun the same command if anything dies)
python -m age_study.collect_calls pairs      --out age_study/data/calls.jsonl
python -m age_study.collect_calls interrupts --out age_study/data/interrupts.jsonl
```
Expected: ~1,050 chat calls + ~2,000 four-token completion calls.

## 4. Bring back and analyze (laptop)
```sh
scp pod:.../age_study/data/{calls,interrupts}.jsonl age_study/data/
python -m age_study.replay  --data age_study/data          # ~2 min on 8 cores
python -m age_study.analyze --data age_study/data --split val    # develop on VAL only
# freeze: no more changes to common.py / analyze.py choices after this line
python -m age_study.analyze --data age_study/data --split test   # report once
python -m age_study.demo    --data age_study/data
```
**Stop the pod** as soon as step 3 finishes.

## What to check in the pilot before spending on the full run
- Deliberate fallback rate (no final letter) under ~10%. If higher, raise `DELIB_MAX_TOKENS`.
- Deliberate median tokens. Rates are frozen at 2000/500/125 tok/turn: with a ~1.5k median this gives
  ~0, ~3 and ~12 turns of delay. If the median is far off (e.g. 6k), rescale `RATES` once, now, and note it.
- Fast answers parse (they should: `enable_thinking=False`, 16-token cap).

## Worksheet experiment

The worksheet hypothesis is that explicit one-turn calculations and TRAIN examples
improve answer-key agreement. Compare the four variants with the model, sampling,
snapshot split, and example seed held fixed. Use the server command in section 2
and wait for startup. Copy the uncommitted worksheet code and the repo's actor
prompt modules to the pod, or run the collector from your local checkout against
the pod URL.

```sh
base_url=http://localhost:8000/v1
python -m age_study.worksheet.smoke_test --base-url "$base_url" --variant all --n 5
```

The smoke takes the first five TRAIN boards and draws examples from other TRAIN
boards with seed 0. A parsed smoke reply is one with a recognized answer line.
Check the printed format flags, spans, safety labels and answer decisions. Smoke
logs append under `age_study/data/smoke/`. For a local test without the model,
add `--fake --out-dir /tmp/freeway-worksheet-smoke`.

If revisions are needed, preserve the original instructions and smoke logs.
Copy `age_study/worksheet/worksheet_v1.txt` to `worksheet_v2.txt` next to it, edit
that copy and point `INSTRUCTIONS` in `prompts.py` at it. Label each revision
in the text and record what the TRAIN smoke showed. Use a fresh
`--out-dir` for each smoke revision. Make at most three revisions after v1,
using TRAIN boards only, then freeze the prompt, example seed and sampling.
Stop and review if the pilot still fails after those revisions. Confirm the
GPU budget before launching TEST.

```sh
mkdir -p worksheet_calls
for variant in worksheet worksheet_examples thinking thinking_examples; do
    python -m age_study.collect_calls worksheet --split test --variant "$variant" \
        --base-url "$base_url" --out "worksheet_calls/$variant.jsonl" || break
done
```

Use a fresh output directory for the frozen prompt. Resume a stopped run
with the same arguments and files. Each completed job, including recorded
request failures, is skipped on resume. The manifest is in the JSONL records
(snapshot ID, split, variant, model, model sampling seed 7, exact prompt and
hash). The run uses one call per variant per TEST board, capped at 512 completion
tokens for worksheet variants and 8192 for thinking variants. Record actual
token usage, pod time and cost. Finish when all four logs cover the full TEST
split. Download the logs and frozen prompt before stopping the pod.

```sh
scp -r pod:/path/to/ReasoningEffortInDynamicEnvironments/worksheet_calls ./
scp pod:/path/to/ReasoningEffortInDynamicEnvironments/age_study/worksheet/worksheet_v2.txt ./
```

Substitute the actual frozen instruction filename in the download command.
Verify all four output files arrived, then stop the pod in RunPod.

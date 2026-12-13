#!/usr/bin/env bash
# Ablation run: Think Now, Think Earlier and its two ablations on the 12 final live games
# (E/H x seeds 2-7), speed 1000, B=1000, prompt variant C. Resumable.
# Needs the vLLM server from setup.sh on 127.0.0.1:8000.
# Writes /workspace/freeway-ablation/{ablation.jsonl,ablation.log,manifest.json,offline_tests.log,summary/}
# and touches /workspace/ABLATION_DONE when finished.
# Usage: nohup setsid bash anticipate/pod/ablation_run.sh > /dev/null 2>&1 &
set -u
cd /workspace/repo
OUT=/workspace/freeway-ablation
mkdir -p "$OUT"

# Offline tests first; stop before any model call if they fail.
python -m unittest anticipate.tests.test_ablation anticipate.tests.test_experiment \
  anticipate.tests.test_planner > "$OUT/offline_tests.log" 2>&1 \
  || { echo "offline tests failed $(date)" > /workspace/ABLATION_DONE; exit 1; }

python - "$OUT/manifest.json" <<'PY'
import json, subprocess, sys, urllib.request
from importlib.metadata import version
from age_study.collect_calls import MODEL, TEMPERATURE, TOP_P
from anticipate.conditions import MODEL_SEED
from anticipate.run_experiment import ABLATION_ARMS, ABLATION_B, ABLATION_SPEED, FINAL_SEEDS
models = json.load(urllib.request.urlopen("http://127.0.0.1:8000/v1/models"))
manifest = dict(
    stage="ablation", git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    arms=list(ABLATION_ARMS), speed=ABLATION_SPEED, B=ABLATION_B, variant="C", seeds=list(FINAL_SEEDS),
    difficulties=["E", "H"], max_turns=100, model=MODEL, served_models=models, model_seed=MODEL_SEED,
    temperature=TEMPERATURE, top_p=TOP_P, vllm=version("vllm"), torch=version("torch"),
    gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip(),
)
json.dump(manifest, open(sys.argv[1], "w"), indent=1)
PY

python -u -m anticipate.run_experiment --ablation --model-url http://127.0.0.1:8000/v1 \
  --variant C --workers 48 --max-hours 2 --out "$OUT/ablation.jsonl" > "$OUT/ablation.log" 2>&1
status=$?
python -m anticipate.analysis.summarize_ablation --results "$OUT/ablation.jsonl" --out "$OUT/summary" \
  >> "$OUT/ablation.log" 2>&1
echo "exit $status $(date)" > /workspace/ABLATION_DONE

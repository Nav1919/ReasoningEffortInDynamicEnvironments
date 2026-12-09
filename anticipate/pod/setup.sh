#!/usr/bin/env bash
# Prepare a fresh RunPod GPU pod (PyTorch template, volume at /workspace) and start the model server.
# Usage: nohup bash anticipate/pod/setup.sh > /workspace/setup.log 2>&1 &
# Then wait until `curl -sf localhost:8000/v1/models` answers (about 5 minutes on an A100).
set -x
cd /workspace
export HF_HOME=/workspace/hf TMPDIR=/workspace/tmp
mkdir -p "$TMPDIR"
[ -d repo ] || git clone https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments.git repo
cd repo && git fetch origin anticipatory-reasoning && git checkout -B anticipatory-reasoning FETCH_HEAD && git log --oneline -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
pip install -q --ignore-installed PyJWT
pip install -q -U vllm "transformers>=4.51" pandas scikit-learn matplotlib \
  "realtime-gym @ git+https://github.com/SALT-NLP/RealtimeGym.git@3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b"
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
nohup setsid vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 16384 --reasoning-parser qwen3 \
  --gpu-memory-utilization 0.92 --seed 0 > /workspace/vllm.log 2>&1 &
echo SETUP_DONE

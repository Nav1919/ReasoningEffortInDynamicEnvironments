#!/usr/bin/env bash
export HF_HOME=/workspace/hf TMPDIR=/workspace/tmp
until grep -q SETUP_DONE /workspace/setup.log; do sleep 15; done
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 15; done
echo "server ready $(date)" > /workspace/launch.log
cd /workspace/repo && git log --oneline -1 >> /workspace/launch.log
bash anticipate/pod/ablation_run.sh
echo "ablation script returned $? $(date)" >> /workspace/launch.log

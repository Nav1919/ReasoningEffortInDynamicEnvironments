#!/usr/bin/env bash
# Final run: every condition on held-out seeds 2-7 (100 trap states + 12 full games), resumable.
# Writes /workspace/freeway-final/final.jsonl and touches /workspace/FINAL_DONE when the runner exits.
# Usage: VARIANT=C nohup setsid bash anticipate/pod/final_run.sh > /dev/null 2>&1 &
cd /workspace/repo
mkdir -p /workspace/freeway-final
python -u -m anticipate.run_experiment --final --model-url http://127.0.0.1:8000/v1 \
  --variant "${VARIANT:-C}" --workers 96 --max-hours 3 --out /workspace/freeway-final/final.jsonl \
  > /workspace/freeway-final/final.log 2>&1
echo "exit $? $(date)" > /workspace/FINAL_DONE

#!/usr/bin/env bash
# Choose the plan prompt variant: run check_planner for every variant x budget in parallel
# (20 trap boards from dev seeds 0-1 each). Outputs /workspace/pc_<variant>_<budget>.txt.
# Pick the variant that escapes the trap most often; it is passed to the final run.
# Usage: nohup bash anticipate/pod/planner_check.sh > /workspace/planner_check.txt 2>&1 &
cd /workspace/repo
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 10; done
echo SERVER_READY "$(date)"
for v in A B C; do
  for b in 1000 2000; do
    python -u -m anticipate.check_planner --model-url http://127.0.0.1:8000/v1 --budgets "$b" --variants "$v" --n 20 \
      > "/workspace/pc_${v}_${b}.txt" 2>&1 &
  done
done
wait
echo PLANNER_DONE "$(date)"

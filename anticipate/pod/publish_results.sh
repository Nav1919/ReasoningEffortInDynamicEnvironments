#!/usr/bin/env bash
# Wait for the final run, then publish final.jsonl to a GitHub results branch with run_all.sh
# (all cases are already finished, so the runner resumes and skips them, then pushes).
# Enter the token without echoing it, then start this in the background from the same shell:
#   read -s -p "GitHub token: " GITHUB_TOKEN && export GITHUB_TOKEN && echo OK
#   nohup setsid bash anticipate/pod/publish_results.sh > /workspace/publish_wait.log 2>&1 &
# Override RESULTS_REPO / RESULTS_BRANCH / VARIANT as needed. Never stops the pod.
cd /workspace/repo
[ -n "$GITHUB_TOKEN" ] || { echo "GITHUB_TOKEN missing"; exit 1; }
echo "token present; waiting for the final run to finish"
until [ -e /workspace/FINAL_DONE ]; do sleep 30; done
echo "publishing at $(date)"
bash anticipate/run_all.sh "${RESULTS_REPO:-https://github.com/shohinirheasarkar/DiagnoseThenFix.git}" \
  "${RESULTS_BRANCH:-anticipate-results}" /workspace/freeway-final 0.5 "${VARIANT:-C}" \
  > /workspace/final_run.log 2>&1 < /dev/null
echo "run_all exited $? at $(date)"

#!/usr/bin/env bash
# Orchestrate live DTF stages and publication on an already configured pod.
# Use the invocation below and see dtf/RUNBOOK.md for the external prerequisites.
# Offline lifecycle tests: dtf/tests/test_runtime.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Gap: real provider, pod, and publishing checks require infrastructure.

# Run the bounded DTF suite on a pod: bash dtf/run_all.sh FORK_URL RESULTS_BRANCH [MAX_HOURS].
# Inputs: endpoint configuration, FIXER_API_KEY, GITHUB_TOKEN, RUNPOD_POD_ID.
# Outputs: stage logs and cache in a results commit; pod cleanup after the push attempt.
set +x
set -euo pipefail
trap '' HUP

worker() {
  local run_dir=$1 variant stage variant_lines
  local -a manifests=()
  local python_bin=${PYTHON_BIN:-python}
  local model_url=${MODEL_URL:-http://127.0.0.1:8000/v1}
  local workers=${DTF_WORKERS:-64}

  stage=worksheet
  begin_stage "$run_dir" "$stage"
  variant_lines=$("$python_bin" -c 'from age_study.collect_calls import WORKSHEET_VARIANTS; print(*WORKSHEET_VARIANTS, sep="\n")')
  [[ -n $variant_lines ]]
  while IFS= read -r variant; do
    "$python_bin" -m age_study.collect_calls worksheet --split test --variant "$variant" \
      --base-url "$model_url" --workers "$workers" --run-dir "$run_dir" \
      --out "$run_dir/$stage/$variant.jsonl"
    check_stage "$run_dir" "$stage"
  done <<< "$variant_lines"

  stage=loop
  begin_stage "$run_dir" "$stage"
  "$python_bin" -m dtf loop --run-dir "$run_dir" --model-url "$model_url" --workers "$workers" \
    --fixer-url "$FIXER_URL" --fixer-model "$FIXER_MODEL"
  check_stage "$run_dir" "$stage"
  manifests=("$run_dir"/*.frozen.json)
  [[ -f ${manifests[0]} ]]

  stage=final
  begin_stage "$run_dir" "$stage"
  "$python_bin" -m dtf final --run-dir "$run_dir" --model-url "$model_url" --workers "$workers" \
    --frozen "${manifests[@]}"
  check_stage "$run_dir" "$stage"
}

begin_stage() {
  mkdir -p "$1/$2"
  printf 'stage=%s calls_done=0 errors=0 malformed=0 elapsed_seconds=0 aborted=false\n' "$2" > "$1/$2/status.txt"
}

check_stage() {
  if grep -q 'aborted=true' "$1/$2/status.txt"; then
    printf 'Stage %s failed the first-50-call health gate.\n' "$2" >&2
    return 1
  fi
}

preflight_error() {
  printf 'Preflight failed: %s\n' "$1" >&2
  exit 2
}

check_endpoint() {
  "${PYTHON_BIN:-python}" - "$1" <<'PYTHON'
import json
import os
import sys
from urllib.request import Request, urlopen

kind = sys.argv[1]
if kind == "model":
    url = os.environ.get("MODEL_URL", "http://127.0.0.1:8000/v1")
    key = os.environ.get("DTF_MODEL_API_KEY", "EMPTY")
    payload = dict(model="Qwen/Qwen3-8B", max_tokens=8, temperature=0,
                   chat_template_kwargs={"enable_thinking": False})
else:
    url, key = os.environ["FIXER_URL"], os.environ["FIXER_API_KEY"]
    payload = dict(model=os.environ["FIXER_MODEL"], max_tokens=16, temperature=0)
url = url.rstrip("/").removesuffix("/chat/completions") + "/chat/completions"
payload["messages"] = [{"role": "user", "content": "Reply with OK."}]
request = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
try:
    with urlopen(request, timeout=15) as response:
        choices = json.load(response).get("choices")
        if not choices or not choices[0].get("message"):
            sys.exit(1)
except Exception:
    sys.exit(1)
PYTHON
}

pack_results() {
  local file listing remaining note="$destination/omitted-large-files.txt"
  listing=$(mktemp "$run_dir/.pack.XXXXXXXX") || return 1
  find "$destination" -type f -size +20000000c -print0 > "$listing" || return 1
  while IFS= read -r -d '' file; do
    [[ ! -e "$file.gz" ]] || return 1
    gzip -c -- "$file" > "$file.gz" && rm -- "$file" || return 1
  done < "$listing"
  find "$destination" -type f -size +95000000c -print0 > "$listing" || return 1
  while IFS= read -r -d '' file; do
    printf '%s (original retained in %s)\n' "${file#"$destination/"}" "$run_dir" >> "$note" || return 1
    rm -- "$file" || return 1
  done < "$listing"
  rm -- "$listing" || return 1
  remaining=$(find "$destination" -type f -size +95000000c -print -quit) || return 1
  [[ -z $remaining ]]
}

if [[ ${1:-} == --worker ]]; then
  worker "$2"
  exit
fi

if (( $# < 2 || $# > 3 )); then
  printf 'Usage: bash dtf/run_all.sh FORK_URL RESULTS_BRANCH [MAX_HOURS]\n' >&2
  exit 2
fi
fork_url=$1
branch=$2
hours=${3:-${MAX_HOURS:-3}}
[[ $fork_url =~ ^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?$ ]] || exit 2
[[ $hours =~ ^([1-9][0-9]*([.][0-9]+)?|0[.][0-9]*[1-9][0-9]*)$ ]] || exit 2
: "${FIXER_API_KEY:?required}" "${GITHUB_TOKEN:?required}" "${RUNPOD_POD_ID:?required}"
: "${FIXER_URL:?required}" "${FIXER_MODEL:?required}"
[[ ${TMPDIR:-} == /* && -d $TMPDIR ]] || preflight_error "set TMPDIR to a directory on the /workspace volume"
persistent_dir=$(realpath -- "$TMPDIR") || preflight_error "cannot resolve TMPDIR"
case "$persistent_dir" in
  /workspace|/workspace/*) ;;
  *) preflight_error "TMPDIR must resolve under /workspace (got $persistent_dir)" ;;
esac
[[ -w $TMPDIR ]] || preflight_error "TMPDIR must be writable"

root=$(git rev-parse --show-toplevel)
cd "$root"
git check-ref-format "refs/heads/$branch"
git_name=$(git config --get user.name) && [[ -n $git_name ]] || preflight_error "Git user.name is unset"
git_email=$(git config --get user.email) && [[ -n $git_email ]] || preflight_error "Git user.email is unset"
runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1 || preflight_error "runpodctl could not find pod $RUNPOD_POD_ID"
df -Pk "$TMPDIR" | awk 'NR == 2 {ok = $4 > 4882812} END {exit !ok}' ||
  preflight_error "the /workspace volume needs more than 5 GB free"
check_endpoint model || preflight_error "Qwen model endpoint did not return a chat response"
check_endpoint fixer || preflight_error "fixer endpoint did not return an authenticated chat response"

run_dir=$(mktemp -d "$TMPDIR/freeway-dtf.XXXXXXXX")
printf 'Run directory: %s\n' "$run_dir"
destination="results/${run_dir##*/}"
child=
finish() {
  local run_status=$? auth
  trap - EXIT
  trap '' INT TERM HUP
  set +e
  printf 'exit_code=%s\n' "$run_status" > "$run_dir/run-status.txt"
  if mkdir -p results && mkdir "$destination" && cp -a "$run_dir/." "$destination/" &&
     pack_results && git add -f -- "$destination" &&
     GIT_AUTHOR_NAME="$git_name" GIT_AUTHOR_EMAIL="$git_email" \
     GIT_COMMITTER_NAME="$git_name" GIT_COMMITTER_EMAIL="$git_email" \
       git commit --only -m "Save Freeway DTF pod results" -- "$destination"; then
    auth=$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 | tr -d '\n')
    if GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0= \
       GIT_CONFIG_KEY_1=http.https://github.com/.extraHeader GIT_CONFIG_VALUE_1="Authorization: Basic $auth" \
       git push "$fork_url" "HEAD:refs/heads/$branch"; then
      runpodctl remove pod "$RUNPOD_POD_ID" || exit 1
      exit "$run_status"
    fi
  fi
  runpodctl stop pod "$RUNPOD_POD_ID"
  if (( run_status == 0 )); then
    exit 1
  fi
  exit "$run_status"
}

on_signal() {
  local code=$1
  if [[ -n $child ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" || true
  fi
  exit "$code"
}

trap finish EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
timeout --kill-after=30s "${hours}h" bash "$root/dtf/run_all.sh" --worker "$run_dir" \
  > "$run_dir/worker.log" 2>&1 &
child=$!
wait "$child"

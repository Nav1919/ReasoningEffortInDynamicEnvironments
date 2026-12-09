<!-- DTF runbook. Run commands from the repo root. Inputs are frozen snapshots,
a Qwen endpoint and optional fixer credentials. Outputs are logs and frozen results. -->

# Freeway diagnosis and repair

The bounded suite runs the six worksheet variants on the existing test split,
then selects DTF fixes on validation, then evaluates each distinct frozen DTF
setup once on the test split. Keep the worksheet outputs out of the fixer
context and out of decisions about validation thresholds or repairs.

## Budget and offline checks

```sh
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s dtf/tests -v
python -m unittest discover -s age_study/tests -v
python -m unittest discover -s age_study/worksheet/tests -v
RUN=$(mktemp -d /tmp/freeway-dtf.XXXXXXXX)
python -m dtf smoke --fake --run-dir "$RUN"
python -m dtf smoke --dry-run
python -m dtf loop --dry-run
```

The smoke uses the first five train boards. The suite dry run lists the
worksheet experiment, validation fixers and final evaluation separately.
Pass `--run-dir "$RUN"` to account for existing cache hits and completed
manifests. With no frozen setups, the estimate uses a projected repair path.
It assumes a 300-token continuation after every uncached budgeted chat and
excludes unplanned retries and external fixer tokens. Overall time also
depends on server throughput, prompt prefill, and replay. The one-hour
wall-clock target needs a live throughput check.

The default reading formats are **ASCII board with car metadata, lane table,
and JSON**. Each reading request uses thinking off and a 16-token response
limit. JSON is the baseline and the board-format fix switches to the lane table.
The cache lives in `responses.sqlite3` in the run directory. Exact prompts,
model IDs, routes, and request settings, including seed, thinking and token
limits, determine cache identity. Reuse the run directory only with the same
frozen model and server configuration. Cache hits retain the original answer
and its token cost for logical-time replay.

DTF allows up to three rounds per fixer by default, with diagnosis, random and
none. It stops early when a round retains no fix. Use `--max-rounds 1` or
`--max-rounds 2` to reduce the workload, and
`--fixers diagnosis random none blind all` to include the optional controls.
The player uses one mode for the entire DTF run, set by `--player-mode`.
The default is `thinking_budget`. The full budgeted versus unbudgeted
comparison belongs to the standalone worksheet experiment.

## Unattended pod run

At deploy, attach a persistent network volume of about **20 GB** at
`/workspace`. Use a Linux pod with Bash, GNU `timeout`, `nohup`, `setsid`, Git,
`runpodctl`, RealtimeGym, Transformers, and vLLM. The model endpoint must expose
raw completions for the budgeted continuation. Configure Git `user.name` and
`user.email`. Export `FIXER_API_KEY`, `GITHUB_TOKEN`, `RUNPOD_POD_ID`,
`FIXER_URL`, and `FIXER_MODEL` before launching. Use a fresh results branch on a
GitHub fork you can push to. `MODEL_URL` defaults to
`http://127.0.0.1:8000/v1`. `PYTHON_BIN`, `DTF_WORKERS`, and `MAX_HOURS` can
override the Python command, 64 workers, and three-hour deadline.

Start the model server from the activated Python environment.

```sh
export TMPDIR=/workspace/dtf-tmp
mkdir -p "$TMPDIR"
nohup setsid vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 16384 \
  --reasoning-parser qwen3 --gpu-memory-utilization 0.92 --seed 0 \
  > /workspace/vllm.log 2>&1 &
tail -f /workspace/vllm.log
```

Once vLLM reports that application startup is complete, launch from the repository
root. The preflight checks the persistent path, more than 5 GB of free space,
the Git identity, the pod lookup, and one short request to each API endpoint.

```sh
nohup setsid bash dtf/run_all.sh https://github.com/OWNER/FORK dtf-results \
  > /workspace/run.out 2>&1 &
```

Watch the launcher log for the run directory, then read the status files as the
stages start. The processes continue when the terminal closes.

```sh
tail -f /workspace/vllm.log /workspace/run.out
# After the launcher prints "Run directory", use its path below.
RUN_DIR=$(sed -n 's/^Run directory: //p' /workspace/run.out | tail -n 1)
tail -f "$RUN_DIR/worker.log"
find "$RUN_DIR" -name status.txt -exec cat {} +
```

Each stage writes a `status.txt` with network Qwen calls, errors, malformed
responses and elapsed time. The gate checks the first 50 uncached Qwen
responses. Three transport errors or eight malformed answers abort the stage.
Capped reasoning prefixes awaiting continuation are intermediate responses.
Worksheet retries and forced completions contribute their own calls. The
worker stops at the first failed stage and preserves its completed outputs.
The outer script copies the run into top-level `results/` and gzips files over
20 MB. Files still over 95 MB stay on the persistent volume and are listed in
`omitted-large-files.txt`. It commits the remaining files and attempts the fork
push before requesting pod removal. A failed save or push requests a pod stop.
A preflight failure exits before the worker and pod cleanup are armed.
After startup the runner ignores SIGHUP and handles INT, TERM, worker crashes,
and timeout. Result preservation runs after the worker deadline.

## Scoring and replay

- Reading scores the active format. The probes retain per-board scores for pairing.
- A repair must gain at least 0.05 on the first failing stage and lose at most 0.05
  lanes on the six-world mean. The lower bound of its paired 90% percentile
  bootstrap interval must exceed zero. Resampling uses 2,000 draws, seed 0,
  and validation boards as the paired unit.
- Forecast scores exact span pairs, with separate fast, slow and wrapping scores.
  Decision scores immediate simulator safety and reports adherence to the model's
  own worksheet. Malformed worksheets receive one thinking-off retry with parser
  feedback. Remaining malformed answers are tracked separately.
- Timing matches before/after replay horizons. The repair is a fixed rule that
  turns thinking off at 250 tokens per turn. The age-study selector is a separate
  policy.
- Train uses seeds 0–3, validation uses 4, and test uses 5–7. Qwen uses sampling
  seed 7, temperature 0.6 and top-p 0.95. The random fixer's default seed is 473.
  The budgeted chat limit is 2,000. An unfinished trace is continued with a
  512-token worksheet limit. Unbudgeted chat allows 8,192 tokens.

Historical fake outputs show the [train smoke](examples/fake_run/train-smoke.jsonl),
[diagnosis](examples/fake_run/diagnosis.json), [paired loop](examples/fake_run/loop.jsonl),
and [budget-capped worksheet](examples/fake_run/budget-capped.json).

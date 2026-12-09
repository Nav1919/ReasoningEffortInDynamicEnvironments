"""Test cache, health gate and pod trap offline. Run DTF unittest discovery.
Inputs: fake responses and shell commands. Outputs: assertions and no real deployment.
"""
import gzip
import os
import sys
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from dtf.clients import reading_payload
from dtf.dry_run import Estimate
from dtf.runtime import RunRuntime, StageAbort, answer_obj


def reply(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 2}}


class AnswerParsingTests(unittest.TestCase):
    def test_answer_found_after_reasoning_or_in_code_block(self):
        self.assertEqual(answer_obj('{"answer": 3}')["answer"], 3)
        self.assertEqual(answer_obj('Count lanes 2 and 5.\n```json\n{"answer": 2}\n```')["answer"], 2)
        self.assertEqual(answer_obj('{"answer": 1} then {"answer": true}')["answer"], True)
        with self.assertRaises(ValueError):
            answer_obj("no answer here")


class CacheTests(unittest.TestCase):
    def test_reuse_exact_payload_and_dry_run_skip(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = RunRuntime(folder, "loop")
            calls = []

            def transport(route, payload):
                calls.append((route, payload))
                return reply('{"answer": 0}'), None, 0.0

            route = "/chat/completions"
            base = reading_payload("Exact prompt")
            for payload in (base, base, dict(base, seed=8), dict(base, max_tokens=17),
                            dict(base, temperature=0), dict(base, model="other"),
                            dict(base, chat_template_kwargs={"enable_thinking": True})):
                runtime.send(route, payload, "reading", transport)
            self.assertEqual(len(calls), 6)
            estimate = Estimate(folder)
            estimate.request("Exact prompt", "reading")
            self.assertEqual(estimate.totals(), (0, 0))
            estimate.request("Exact prompt ", "reading")
            estimate.request("Exact prompt ", "reading")
            self.assertEqual(estimate.totals(), (1, 256))

    def test_first_fifty_gate_errors_and_malformed(self):
        cases = ((3, 0, True), (0, 26, True), (2, 25, False))
        for errors, malformed, abort in cases:
            with self.subTest(errors=errors, malformed=malformed), tempfile.TemporaryDirectory() as folder:
                runtime = RunRuntime(folder, "worksheet")
                health = runtime.health
                for i in range(50):
                    idx = health.reserve()
                    health.finish(idx, i < errors, errors <= i < errors + malformed)
                status = (Path(folder) / "worksheet/status.txt").read_text()
                self.assertIn(f"calls_done=50 errors={errors} malformed={malformed}", status)
                if abort:
                    with self.assertRaises(StageAbort):
                        health.reserve()
                else:
                    self.assertEqual(health.reserve(), 51)

    def test_completed_worksheet_and_forced_completion_are_cached(self):
        from age_study.collect_calls import THINKING_BUDGET

        class Tokenizer:
            def apply_chat_template(self, *_args, **_kwargs):
                return "fake-template\n"

        with tempfile.TemporaryDirectory() as folder:
            runtime = RunRuntime(folder, "worksheet")
            events = []
            clean = "U -> lane 3: no cars => SAFE\nS -> lane 2: no cars => SAFE\nD -> lane 1: no cars => SAFE\nAnswer: U"

            def transport(route, _payload):
                events.append(route)
                if route == "/chat/completions":
                    response = dict(choices=[dict(message={"content": "", "reasoning_content": "Cut"},
                                                  finish_reason="length")],
                                    usage={"completion_tokens": THINKING_BUDGET})
                else:
                    response = {"choices": [{"text": clean}], "usage": {"completion_tokens": 15}}
                return response, None, 0

            first = runtime.worksheet("board", "thinking_budget", 7, transport, Tokenizer())
            second = RunRuntime(folder, "final").worksheet("board", "thinking_budget", 7, transport, Tokenizer())
            self.assertEqual(events, ["/chat/completions", "/completions"])
            self.assertEqual((first["uncached_calls"], second["uncached_calls"]), (2, 0))
            self.assertEqual(second["total_tokens"], THINKING_BUDGET + 15)
            estimate = Estimate(folder)
            estimate.request("board", "thinking_budget")
            self.assertEqual(estimate.totals(), (0, 0))


class PodScriptTests(unittest.TestCase):
    def run_pod(self, root, **settings):
        script = Path(__file__).resolve().parents[1] / "run_all.sh"
        (root / "dtf").mkdir()
        shutil.copyfile(script, root / "dtf/run_all.sh")
        bin_dir = root / "bin"
        bin_dir.mkdir()
        self.fake(bin_dir, "git", """case "$1" in
  rev-parse) printf '%s\n' "$FAKE_ROOT";;
  config) [ "$FAIL_AT" != "$3" ] && printf 'Offline Researcher\n';;
  add) printf 'git add\n' >> "$EVENTS";;
  commit) printf 'git commit\n' >> "$EVENTS";;
  push) printf 'git push\n' >> "$EVENTS"; exit "$PUSH_EXIT";;
esac
""")
        self.fake(bin_dir, "realpath", """if [ "$FAIL_AT" = tmp ]; then
  printf '/tmp/invalid\n'
else
  printf '/workspace/test-fixture\n'
fi
""")
        self.fake(bin_dir, "df", """printf 'Filesystem Blocks Used Available Capacity Mounted\n'
if [ "$FAIL_AT" = disk ]; then
  printf 'fake 9000000 8000000 1000000 88%% /workspace\n'
else
  printf 'fake 9000000 1000000 8000000 12%% /workspace\n'
fi
""")
        self.fake(bin_dir, "timeout", """printf 'timeout %s\n' "$2" >> "$EVENTS"
printf 'partial output\n'
if [ "$SEND_HUP" = yes ]; then kill -HUP "$PPID"; fi
if [ "$BIG_FILES" = yes ]; then
  for name in compressible.sqlite3 oversized.sqlite3; do
    printf 'probe\n' > "$6/$name"
    dd if=/dev/null of="$6/$name" bs=1048576 seek=21 2>/dev/null
  done
fi
if [ "$WORKER_EXIT" -eq 0 ]; then
  shift 2
  exec "$@"
fi
exit "$WORKER_EXIT"
""")
        self.fake(bin_dir, "gzip", """case "$3" in
  */oversized.sqlite3) exec "$REAL_PYTHON" -c 'import sys; sys.stdout.buffer.truncate(95_000_001)';;
  *) exec /usr/bin/gzip "$@";;
esac
""")
        self.fake(bin_dir, "runpodctl", """if [ "$1" = get ]; then
  [ "$FAIL_AT" != pod ]
else
  printf 'pod %s\n' "$1" >> "$EVENTS"
fi
""")
        self.fake(bin_dir, "fake-python", """if [ "$1" = "-" ]; then
  [ "$FAIL_AT" != "$2" ]
  exit
fi
if [ "$1" = "-c" ]; then
  printf 'worksheet\nthinking_budget\n'
  exit
fi
if [ "$SEND_HUP" = yes ]; then kill -HUP "$PPID"; fi
printf 'stage %s %s\n' "$2" "$3" >> "$EVENTS"
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--run-dir" ]; then
    shift
    run_dir=$1
  fi
  if [ "$1" = "loop" ]; then
    loop=yes
  fi
  shift
done
if [ "${loop:-}" = "yes" ]; then
  touch "$run_dir/diagnosis.frozen.json"
fi
""")
        events = root / "events"
        events.touch()
        env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                   FAKE_ROOT=str(root), EVENTS=str(events), TMPDIR=str(root),
                   WORKER_EXIT="0", PUSH_EXIT="0", FAIL_AT="", SEND_HUP="", BIG_FILES="",
                   MAX_HOURS="",
                   PYTHON_BIN="fake-python", REAL_PYTHON=sys.executable,
                   FIXER_API_KEY="secret-fixer", GITHUB_TOKEN="secret-git",
                   RUNPOD_POD_ID="offline-pod", FIXER_URL="fake", FIXER_MODEL="fake")
        env.update(settings)
        completed = subprocess.run(
            ["bash", str(root / "dtf/run_all.sh"), "https://github.com/owner/repo", "dtf-results"],
            cwd=root, env=env, capture_output=True, text=True, timeout=15)
        return completed, events.read_text().splitlines()

    def test_trap_preserves_results_before_push_then_removes_or_stops(self):
        for worker_exit, push_exit, pod_action in ((0, 0, "remove"), (124, 0, "remove"),
                                                 (1, 0, "remove"), (0, 1, "stop"), (124, 1, "stop")):
            with self.subTest(worker_exit=worker_exit, push_exit=push_exit), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                completed, lines = self.run_pod(root, WORKER_EXIT=str(worker_exit), PUSH_EXIT=str(push_exit))
                self.assertEqual(completed.returncode, worker_exit or push_exit, completed.stderr)
                self.assertEqual(lines[0], "timeout 3h")
                self.assertEqual(lines[-4:], ["git add", "git commit", "git push", f"pod {pod_action}"])
                if worker_exit == 0:
                    self.assertEqual(lines[1:-4], ["stage age_study.collect_calls worksheet"] * 2
                                     + ["stage dtf loop", "stage dtf final"])
                dest, = (root / "results").iterdir()
                self.assertEqual((dest / "run-status.txt").read_text(), f"exit_code={worker_exit}\n")
                self.assertIn("partial output", (dest / "worker.log").read_text())
                self.assertNotIn("secret", (dest / "worker.log").read_text() + completed.stderr)

    def test_hup_is_ignored_by_runner_and_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            completed, lines = self.run_pod(Path(folder), SEND_HUP="yes")
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("stage dtf final", lines)
            self.assertEqual(lines[-1], "pod remove")

    def test_pack_gzips_and_omits_results_that_are_still_too_large(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            completed, lines = self.run_pod(root, BIG_FILES="yes", WORKER_EXIT="124")
            self.assertEqual(completed.returncode, 124, completed.stderr)
            result, = (root / "results").iterdir()
            persisted, = root.glob("freeway-dtf.*")
            self.assertGreater((persisted / "oversized.sqlite3").stat().st_size, 20_000_000)
            with gzip.open(result / "compressible.sqlite3.gz", "rb") as packed:
                self.assertEqual(packed.read(6), b"probe\n")
            self.assertFalse((result / "compressible.sqlite3").exists())
            self.assertFalse((result / "oversized.sqlite3.gz").exists())
            self.assertIn("oversized.sqlite3.gz", (result / "omitted-large-files.txt").read_text())
            self.assertEqual(lines[-1], "pod remove")

    def test_failed_preflights_never_start_worker_or_manage_pod(self):
        for failure, message in (("tmp", "TMPDIR must resolve under /workspace"),
                                 ("user.name", "Git user.name"), ("user.email", "Git user.email"),
                                 ("disk", "more than 5 GB"),
                                 ("model", "Qwen model endpoint"), ("fixer", "fixer endpoint")):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                completed, lines = self.run_pod(root, FAIL_AT=failure)
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertIn(message, completed.stderr)
                self.assertEqual(lines, [])
                self.assertFalse((root / "results").exists())

    def test_missing_pod_lookup_only_warns(self):
        with tempfile.TemporaryDirectory() as folder:
            completed, _ = self.run_pod(Path(folder), FAIL_AT="pod")
            self.assertNotEqual(completed.returncode, 2, completed.stderr)
            self.assertIn("self-shutdown unavailable", completed.stdout + completed.stderr)

    @staticmethod
    def fake(bin_dir, name, content):
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + content)
        path.chmod(0o755)

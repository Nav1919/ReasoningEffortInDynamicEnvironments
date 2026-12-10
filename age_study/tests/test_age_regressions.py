"""Exercise observation-age snapshot, replay, and collection regressions.

Run: python -m unittest age_study.tests.test_age_regressions -v
The grids and snapshots use seeded Freeway. Temporary JSONL files, mocked
replies, and a fake tokenizer keep collection tests offline.
Historical rate and preload changes: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/64
"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from age_study import collect_calls as calls
from age_study.build_snapshots import build
from age_study.common import RATES, RATE_NAMES, make_env, plain
from age_study.replay import score_snapshot


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class SnapshotRegressionTests(unittest.TestCase):
    def test_seeded_bank_is_unique_and_observations_can_be_recreated(self):
        settings = dict(per_source=8, rollouts=2, every=1, max_turn=5, eps=0,
                        seed=473, env_seeds=(0, 4, 5))
        with redirect_stdout(StringIO()):
            first = build(**settings)
            self.assertEqual(first, build(**settings))

        self.assertEqual({(row["difficulty"], row["seed"]) for row in first},
                         {(difficulty, seed) for difficulty in ("E", "H") for seed in (0, 4, 5)})
        self.assertEqual(len({row["id"] for row in first}), len(first))
        world_states = set()
        for row in first:
            env, actual = make_env(row["difficulty"], row["seed"], row["prefix"])
            self.assertEqual(actual, row["actual_seed"])
            self.assertEqual(plain(env.observe()), row["observation"])
            self.assertEqual(len(row["prefix"]), row["turn"])
            self.assertEqual(row["split"], {0: "train", 4: "val", 5: "test"}[row["seed"]])
            key = (row["difficulty"], row["seed"], env.pos, json.dumps(plain(env.cars)))
            self.assertNotIn(key, world_states)
            world_states.add(key)


class RateRegressionTests(unittest.TestCase):
    def test_rescaled_rate_grid_and_common_end_turn(self):
        self.assertEqual(RATES, (4000, 1000, 250))
        self.assertEqual(RATE_NAMES, {4000: "slow", 1000: "medium", 250: "fast"})
        snap = dict(id="rate-fixture", difficulty="E", seed=0, prefix="", split="train",
                    source="E-s0-r0", features={})
        paired = {
            "fast": {"executed_action": "U", "tokens": 16},
            "deliberate": {"executed_action": "S", "tokens": 2100},
        }
        scored = score_snapshot((snap, paired, {500: "D"}))
        expected = {4000: (0, 0), 1000: (2, 0), 250: (8, 2)}
        self.assertEqual([(row["rate"], row["age"]) for row in scored],
                         [(rate, age) for rate in (4000, 1000, 250) for age in (0, 2)])
        for row in scored:
            with self.subTest(rate=row["rate"], age=row["age"]):
                deliberate_delay, cut_delay = expected[row["rate"]]
                candidates = row["cands"]
                self.assertEqual({key for key in candidates if key.startswith("cut")},
                                 {"cut250", "cut500", "cut1000", "cut2000", "cut4000"})
                self.assertEqual(candidates["fast"]["delay"], 0)
                self.assertEqual(candidates["fast_plus_delay"]["action"], "U")
                self.assertEqual(candidates["fast_plus_delay"]["delay"], deliberate_delay)
                self.assertEqual(candidates["deliberate"]["delay"], deliberate_delay)
                self.assertEqual(candidates["cut500"]["delay"], cut_delay)
                self.assertEqual(candidates["cut4000"], candidates["deliberate"])
                self.assertEqual(row["total_turns"], row["age"] + deliberate_delay + 5)


class CollectionRegressionTests(unittest.TestCase):
    def test_interrupt_cli_preloads_tokenizer_before_workers_and_filters_cuts(self):
        main_thread = threading.get_ident()
        preload_threads = []
        requests = []
        reasoning = "r" * 1000

        class FakeTokenizer:
            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt,
                                    enable_thinking):
                return messages[0]["content"] + " :: "

            def encode(self, text, *, add_special_tokens):
                return list(text)

            def decode(self, token_ids):
                return "".join(token_ids)

        tok = FakeTokenizer()

        def get_tokenizer():
            if threading.get_ident() == main_thread:
                preload_threads.append(main_thread)
            elif not preload_threads:
                raise AssertionError("Interrupt worker attempted tokenizer access before preload")
            return tok

        def fake_post(url, route, payload):
            self.assertNotEqual(threading.get_ident(), main_thread)
            requests.append((url, route, payload))
            return {"choices": [{"text": "D"}]}, None, .125

        with TemporaryDirectory() as folder:
            path = Path(folder)
            snapshots, previous, output = [path / n for n in ("snaps.jsonl", "calls.jsonl", "out.jsonl")]
            write_jsonl(snapshots, [
                {"id": "chosen", "prompt_deliberate": "BOARD"},
                {"id": "other", "prompt_deliberate": "OUTSIDE LIMIT"},
            ])
            primary = {"id": "chosen", "mode": "deliberate", "rep": 0,
                       "reasoning": reasoning, "reasoning_tokens": 1000}
            write_jsonl(previous, [primary, dict(primary, rep=1), dict(primary, mode="fast"),
                                  dict(primary, reasoning=""), dict(primary, id="other")])
            argv = ["collect_calls", "interrupts", "--snapshots", str(snapshots), "--calls",
                    str(previous), "--out", str(output), "--limit", "1", "--workers", "2",
                    "--base-url", "mock://provider"]
            with patch.object(sys, "argv", argv), patch.object(calls, "tokenizer", side_effect=get_tokenizer), \
                 patch.object(calls, "post", side_effect=fake_post), redirect_stdout(StringIO()):
                calls.main()
            recorded = sorted(calls.load_jsonl(output), key=lambda row: row["cut"])

        self.assertEqual(preload_threads, [main_thread])
        self.assertEqual([(row["key"], row["executed_action"], row["fallback"]) for row in recorded],
                         [("chosen|cut250", "D", False), ("chosen|cut500", "D", False)])
        self.assertTrue(all("full_reasoning" not in row for row in recorded))
        self.assertEqual(sorted((url, route, payload["prompt"], payload["max_tokens"], payload["seed"])
                                for url, route, payload in requests),
                         sorted(("mock://provider", "/completions",
                                 "BOARD :: <think>\n" + "r" * cut + calls.FORCE_ANSWER, 4, 7)
                                for cut in (250, 500)))

    def test_deliberate_reply_without_action_gets_one_followup_and_counts_usage(self):
        job = {"id": "sample", "mode": "deliberate", "seed": 7}
        snap = {"prompt_deliberate": "BOARD"}
        initial = {"choices": [{"message": {"reasoning_content": "look ahead", "content": ""},
                               "finish_reason": "length"}],
                   "usage": {"completion_tokens": 12, "prompt_tokens": 10}}
        followup = {"choices": [{"message": {"content": "U"}}],
                    "usage": {"completion_tokens": 2}}
        with patch.object(calls, "chat", side_effect=[(initial, None, .25), (followup, None, .125)]) as chat, \
             patch.object(calls, "count_tokens", return_value=2):
            row = calls.run_pair_job(job, snap, "mock://provider")

        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args_list[0].args, ("mock://provider", "BOARD", True, 8192, 7))
        self.assertEqual(chat.call_args_list[1].args[2:], (False, 16, 7))
        self.assertIn("no final answer", chat.call_args_list[1].args[1])
        self.assertTrue(row["followup"])
        self.assertFalse(row["fallback"])
        self.assertEqual((row["executed_action"], row["completion_tokens"], row["reasoning_tokens"],
                          row["prompt_tokens"], row["latency_s"]), ("U", 14, 2, 10, .375))

    def test_failed_request_row_is_retained_without_retry(self):
        job = {"id": "sample", "mode": "fast", "seed": 7}
        with patch.object(calls, "chat", return_value=(None, "TimeoutError: timed out", .25)) as chat:
            row = calls.run_pair_job(job, {"prompt_fast": "BOARD"}, "mock://provider")

        chat.assert_called_once_with("mock://provider", "BOARD", False, 16, 7)
        self.assertIsNone(row["action"])
        self.assertIsNone(row["completion_tokens"])
        self.assertEqual(row["executed_action"], "S")
        self.assertEqual(row["error"], "TimeoutError: timed out")
        self.assertTrue(row["fallback"])

    def test_batch_resume_keeps_completed_rows_after_a_worker_exception(self):
        jobs = [{"id": label, "key": label} for label in ("already", "failed", "completed")]

        def worker(job, snap, base_url):
            if job["id"] == "failed":
                raise ValueError("invalid model record")
            return job

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            output = Path(folder) / "records.jsonl"
            write_jsonl(output, [jobs[0]])
            snapshots = {job["id"]: {} for job in jobs}
            with self.assertRaisesRegex(ValueError, "invalid model record"):
                calls.execute(jobs, snapshots, output, worker, "mock://provider", 2)
            self.assertEqual(calls.load_jsonl(output), [jobs[0], jobs[2]])

            calls.execute(jobs, snapshots, output, lambda job, snap, url: job,
                          "mock://provider", 2)
            self.assertEqual(calls.load_jsonl(output), [jobs[0], jobs[2], jobs[1]])

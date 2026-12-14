"""Check CPU baseline request guardrails and reproducibility of saved metrics.

Run: python -m unittest age_study.tests.test_cpu_evidence_regressions -v
Tests use the seeded Freeway simulator, fake model and clock responses, and
read-only published evidence. They never contact Ollama or regenerate figures.
Original baseline and evidence: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68
"""
from collections import Counter
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from age_study import cpu_baselines as baseline
from age_study.cpu_baselines_summary import matched_summary, verify_episodes


EVIDENCE = Path(__file__).resolve().parents[2] / "results" / "final_baselines_cpu"


class ModelGuardTests(unittest.TestCase):
    def setUp(self):
        self.env, _ = baseline.make_env("E", 0)
        self.reply = {"message": {"content": "U"}, "done_reason": "stop", "eval_count": 5}
        self.model = {"name": baseline.MODEL, "size_vram": 0, "digest": "expected"}

    def test_model_request_uses_cpu_and_is_capped_by_remaining_time(self):
        with patch.object(baseline.time, "monotonic", return_value=7), \
             patch.object(baseline, "post_json", return_value=self.reply) as post, \
             patch.object(baseline, "api", return_value={"models": [self.model]}) as api:
            row = baseline.model_call(self.env, "deliberate", 16, 10, "expected")

        endpoint, payload = post.call_args.args
        self.assertEqual(endpoint, "chat")
        self.assertEqual(payload["model"], baseline.MODEL)
        self.assertIs(payload["think"], True)
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertEqual(payload["options"]["num_predict"], 16)
        self.assertEqual(post.call_args.kwargs["timeout_seconds"], 3)
        api.assert_called_once_with("ps", timeout=3)
        self.assertEqual((row["action"], row["tokens"]), ("U", 5))
        self.assertEqual(row["loaded_model"], self.model)

    def test_expired_deadline_never_contacts_model_or_identity_endpoint(self):
        with patch.object(baseline.time, "monotonic", return_value=10), \
             patch.object(baseline, "post_json") as post, patch.object(baseline, "api") as api:
            row = baseline.model_call(self.env, "quick", 16, 10, "expected")

        post.assert_not_called()
        api.assert_not_called()
        self.assertIsNone(row["action"])
        self.assertIsNone(row["tokens"])
        self.assertTrue(row["timed_out"])
        self.assertIn("execution deadline", row["error"])

    def test_rejects_wrong_digest_gpu_or_uncounted_generation(self):
        cases = [
            (dict(self.model, digest="other"), self.reply, "identity check failed"),
            (dict(self.model, size_vram=1024), self.reply, "identity check failed"),
            (self.model, dict(self.reply, eval_count=None), "generation count missing"),
            (self.model, dict(self.reply, eval_count=17), "exceeded the cap"),
        ]
        for served, reply, message in cases:
            with self.subTest(served=served, reply=reply), \
                 patch.object(baseline.time, "monotonic", return_value=7), \
                 patch.object(baseline, "post_json", return_value=reply), \
                 patch.object(baseline, "api", return_value={"models": [served]}):
                with self.assertRaisesRegex(RuntimeError, message):
                    baseline.model_call(self.env, "quick", 16, 10, "expected")


class PublishedEvidenceTests(unittest.TestCase):
    def test_replays_every_published_episode_and_rebuilds_tables(self):
        config = json.loads((EVIDENCE / "config.json").read_text(encoding="utf-8"))
        episodes = baseline.read_rows(EVIDENCE / "episodes.jsonl")
        self.assertEqual((len(config["boards"]), len(episodes)), (20, 80))
        verify_episodes(episodes, config["horizon"])
        summary, coverage = matched_summary(config, episodes)

        actual_csv = io.StringIO(newline="")
        writer = csv.DictWriter(actual_csv, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
        actual_csv.seek(0)
        with (EVIDENCE / "summary.csv").open(encoding="utf-8", newline="") as expected:
            self.assertEqual(list(csv.DictReader(actual_csv)), list(csv.DictReader(expected)))
        self.assertEqual(coverage, json.loads((EVIDENCE / "coverage.json").read_text(encoding="utf-8")))

    def test_tampered_turn_is_rejected_against_simulator(self):
        episode = deepcopy(baseline.read_rows(EVIDENCE / "episodes.jsonl")[0])
        episode["turns"][0]["collision"] = not episode["turns"][0]["collision"]
        with self.assertRaisesRegex(ValueError, "Replay transition differs"):
            verify_episodes([episode], 5)


class ProtocolFreezeTests(unittest.TestCase):
    def test_limited_budget_freezes_balanced_heldout_decision_replays(self):
        estimate = {mode: {"estimated_max_budget_call_s": 1} for mode in ("quick", "deliberate")}
        with TemporaryDirectory() as folder, \
             patch.object(baseline.time, "monotonic", return_value=10), \
             patch.object(baseline, "pilot_estimates", return_value=estimate):
            output = Path(folder)
            (output / "pilot.jsonl").touch()
            config = baseline.select_protocol(output, 105, "actor", 128)
            written = json.loads((output / "config.json").read_text(encoding="utf-8"))

        self.assertEqual(config["protocol"], "decision_replay")
        self.assertEqual((config["horizon"], config["pairs_affordable_with_headroom"]), (5, 39))
        self.assertEqual(Counter((board["difficulty"], board["seed"]) for board in config["boards"]),
                         {("E", 5): 5, ("H", 5): 5, ("E", 6): 5, ("H", 6): 5})
        self.assertEqual(written["boards"], config["boards"])
        self.assertEqual(written["estimated_final_s"], 40)
        self.assertEqual((written["num_gpu"], written["deliberate_cap"]), (0, 128))

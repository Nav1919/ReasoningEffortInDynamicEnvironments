# Check CPU baseline prompt reconstruction, one-call fallback recording, and exclusion of
# interrupted matched groups.
# Run python -m unittest age_study.tests.test_cpu_baselines -v. Uses pinned Freeway
# reconstruction, temporary JSONL, and mocked model calls.
# Covers age_study/cpu_baselines.py, age_study/cpu_baselines_summary.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68.

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from age_study.common import make_env
from age_study.cpu_baselines import STRATEGIES, episode, prompt_for
from age_study.cpu_baselines_summary import matched_summary


class CpuBaselinesTests(unittest.TestCase):
    def setUp(self):
        _, actual = make_env("E", 5, "U")
        self.board = {"id": "a", "difficulty": "E", "seed": 5,
                      "actual_seed": actual, "prefix": "U"}
        self.config = {"protocol": "decision_replay", "horizon": 5, "boards": [self.board],
                       "quick_cap": 16, "deliberate_cap": 128, "model": "installed",
                       "prompt_variant": "actor"}

    def test_snapshot_uses_one_call_and_records_stay_fallback(self):
        call = dict(action=None, tokens=128, latency_s=10.0, truncated=True,
                    invalid=False, timed_out=False, error=None)
        with TemporaryDirectory() as folder, patch(
            "age_study.cpu_baselines.model_call", return_value=call
        ) as model:
            row = episode(self.board, "deliberate", self.config, Path(folder),
                          time.monotonic() + 10, "digest")
            self.assertEqual(model.call_count, 1)
            self.assertEqual(row["environment_turns"], 5)
            self.assertEqual(row["fallback_actions"], ["S"])
            self.assertEqual(row["turns"][0]["action"], "S")
            self.assertEqual(row["truncated_responses"], 1)
            self.assertEqual(row["generated_tokens"], 128)
            raw = json.loads((Path(folder) / "decisions.jsonl").read_text())
            self.assertEqual(raw["observation_turn"], 0)

    def test_interruption_excludes_the_whole_matched_group(self):
        with TemporaryDirectory() as folder, patch(
            "age_study.cpu_baselines.model_call",
            return_value=dict(action="U", tokens=2, latency_s=.5, truncated=False,
                              invalid=False, timed_out=False, error=None)
        ):
            rows = [
                episode(self.board, strategy, self.config, Path(folder),
                        time.monotonic() + (0 if strategy == "deliberate" else 10), "digest")
                for strategy in STRATEGIES
            ]
        summary, coverage = matched_summary(self.config, rows)
        self.assertTrue(all(r["boards"] == 0 for r in summary))
        self.assertEqual(coverage["a"]["deliberate"], "interrupted")
        self.assertEqual(coverage["a"]["quick"], "complete")
        self.assertEqual(rows[-1]["environment_turns"], 0)

    def test_recreated_observation_has_same_prompt(self):
        first, _ = make_env("E", 5, "U")
        second, _ = make_env("E", 5, "U")
        for variant in ("actor", "concise"):
            self.assertEqual(prompt_for(first, variant), prompt_for(second, variant))


if __name__ == "__main__":
    unittest.main()

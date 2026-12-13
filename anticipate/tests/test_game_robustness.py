"""Test archived-case audits and paired bootstrap behavior without a model.

Run with `python -m unittest anticipate.tests.test_game_robustness -v`.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from anticipate.analysis.game_robustness import game_draws, interval, load_audited


def finished_case():
    config = dict(schema=2, backend="vllm", difficulty="E", seed=2, mode="live",
                  snapshot=None, condition="anticipatory", B=1000, variant="C", speed=1000,
                  max_turns=100, model="Qwen/Qwen3-8B", model_seed=7, temperature=0.6, top_p=0.95)
    case_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    row = {k: config[k] for k in ("seed", "condition", "mode", "B", "variant", "speed")}
    row.update(turn=0, actual_seed=200, height=9, height_before=8, goal=True, crash=False,
               tokens=0, model_calls=0, source="reflex", hazard_in=None, job=None)
    return dict(case_id=case_id, status="finished", config=config, rows=[row],
                score=dict(reached_goal=True, turns_to_goal=1, crashes=0, max_height=9))


class GameRobustnessTest(unittest.TestCase):
    def audit_cases(self, cases, message):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cases.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                load_audited(path)

    def test_duplicate_is_an_error(self):
        record = finished_case()
        self.audit_cases([record, record], "duplicate case ID")

    def test_incomplete_is_an_error(self):
        record = finished_case()
        record["status"] = "failed"
        self.audit_cases([record], "incomplete case")

    def test_disagrees_with_trace(self):
        record = finished_case()
        record["score"]["crashes"] = 4
        self.audit_cases([record], "score disagrees with turn log")

    def test_request_total_disagrees_with_job(self):
        record = finished_case()
        record["rows"][0]["model_calls"] = 2
        self.audit_cases([record], "request totals disagree with job")

    def test_partial_grid_is_an_error(self):
        self.audit_cases([finished_case()], "expected 100 saved starts")

    def test_paired_draws_keep_both_difficulty_counts(self):
        draws = game_draws(("E2", "E3", "H2", "H3"), np.random.default_rng(5), n=200)
        np.testing.assert_array_equal((draws < 2).sum(axis=1), np.full(200, 2))
        early, now = np.array([3, 50, 90, 190]), np.array([2, 49, 89, 189])
        self.assertEqual(interval(early - now, draws), {"mean": 1, "low": 1, "high": 1})
        self.assertEqual(interval([0, 0, 0, 1], draws)["mean"], 0.25)

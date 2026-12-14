"""Offline regressions for complete-grid analysis and the published raw evidence.

Run: python -m unittest discover -s train_efficient_reasoning/tests -p test_saved_analysis.py -v
Uses the archived 30 episodes and simulator, without any inference service.
"""
import tempfile
import unittest
from pathlib import Path

from train_efficient_reasoning.analysis.actor_advisor import (
    EVIDENCE, PUBLISHED, aggregate, analyze,
)
from train_efficient_reasoning.run_single_experiment import read_json


class SavedAnalysisTests(unittest.TestCase):
    def test_missing_duplicate_and_incomplete_cells_are_rejected(self):
        rows = read_json(PUBLISHED)['rows']
        variants = [rows[:-1], rows[:-1] + [rows[0]],
                    [{**r, 'status': 'failed'} if i == 0 else r for i, r in enumerate(rows)]]
        for variant in variants:
            with self.subTest(variant=variant[0]['status'], count=len(variant)):
                with self.assertRaises(ValueError):
                    aggregate(variant)

    def test_timeouts_remain_in_denominator_and_reward(self):
        table = {r['words_per_turn']: r for r in aggregate(read_json(PUBLISHED)['rows'])}
        self.assertEqual((table[16]['completed'], table[16]['crossed'], table[16]['mean_reward']), (5, 0, 0))
        self.assertEqual((table[64]['crossed'], table[64]['mean_reward'], table[64]['total_crashes']), (3, 38.6, 127))

    def test_raw_evidence_replays_and_rebuilds_published_values(self):
        with tempfile.TemporaryDirectory() as scratch:
            analyze(EVIDENCE, scratch)
            validation = read_json(Path(scratch) / 'analysis.json')
            self.assertEqual(validation['verified_episodes'], 30)
            self.assertEqual(validation['examples'], ['trajectories/seed_1_tp_8.json.gz', 'trajectories/seed_1_tp_64.json.gz'])

    def test_changed_published_metrics_fail_comparison(self):
        with tempfile.TemporaryDirectory() as scratch:
            published = read_json(PUBLISHED)
            published['rows'][0]['collisions'] += 1
            path = Path(scratch) / 'changed.json'
            import json
            path.write_text(json.dumps(published))
            with self.assertRaisesRegex(ValueError, 'differ from the published'):
                analyze(EVIDENCE, Path(scratch) / 'output', published=path)
            self.assertFalse((Path(scratch) / 'output').exists())

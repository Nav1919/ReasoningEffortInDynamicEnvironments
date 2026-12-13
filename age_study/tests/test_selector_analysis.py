"""Test observation-age scoring and selector training without model inference.

Run: python -m unittest age_study.tests.test_selector_analysis -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from age_study.analyze import apply_choice, cluster_boot, fit_tree, load, tune_threshold


def decision_frame():
    """A favorable early board and an unfavorable late board."""
    return pd.DataFrame({
        "x": [0, 1], "exp_age_at_exec": [1.0, 3.0],
        "u_fast": [0, 2], "u_deliberate": [3, -2],
        "tok_fast": [1, 1], "tok_deliberate": [20, 25],
        "coll_fast": [0, 0], "coll_deliberate": [0, 1],
        "source": ["game-a", "game-b"],
    })


class SelectorAnalysisTests(unittest.TestCase):
    def test_choice_selects_matching_utility_tokens_and_collision(self):
        selected = apply_choice(decision_frame(), [True, False])
        self.assertEqual(selected["u"].tolist(), [3, 2])
        self.assertEqual(selected["tok"].tolist(), [20, 1])
        self.assertEqual(selected["coll"].tolist(), [0, 0])
        self.assertEqual(selected["delib"].tolist(), [1, 0])

    def test_validation_threshold_rejects_the_costly_choice(self):
        self.assertEqual(tune_threshold(decision_frame()), 1.0)

    def test_tree_uses_training_gain_and_validation_utility(self):
        training = pd.DataFrame({"x": np.repeat([0, 1], 20), "gain": np.repeat([3, -4], 20)})
        validation = decision_frame()
        model, hp = fit_tree(training, validation, ["x"])
        np.testing.assert_array_equal(model.predict(validation[["x"]]) > hp["margin"], [True, False])
        self.assertEqual(hp["depth"], 1)

    def test_delay_estimate_does_not_use_validation_or_test_tokens(self):
        def row(split, tokens):
            candidate = dict(tokens=tokens, utility=0, collisions=0, stale=False, action="S", delay=0)
            return dict(id=split, split=split, source=split, difficulty="E", rate=1000, age=2,
                        features={}, cands={"fast": dict(candidate, tokens=1), "deliberate": candidate},
                        paused={"fast": 0, "deliberate": 0})

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scored.jsonl"
            rows = [row("train", 1000), row("val", 30_000), row("test", 80_000)]
            path.write_text("".join(json.dumps(record) + "\n" for record in rows), encoding="utf-8")
            loaded, mean_delib = load(folder)
        self.assertEqual(mean_delib, 1000)
        self.assertEqual(loaded["exp_delib_delay"].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(loaded["exp_age_at_exec"].tolist(), [3.0, 3.0, 3.0])

    def test_bootstrap_resamples_whole_unequal_trajectory_clusters(self):
        rng = Mock()
        rng.integers.return_value = np.array([[0, 0], [0, 1], [1, 1]])
        mean, low, high = cluster_boot(np.array([0, 0, 9]), ["a", "a", "b"], rng, n=3)
        rng.integers.assert_called_once_with(0, 2, size=(3, 2))
        self.assertEqual(mean, 3)
        self.assertAlmostEqual(low, 0.15)
        self.assertAlmostEqual(high, 8.7)

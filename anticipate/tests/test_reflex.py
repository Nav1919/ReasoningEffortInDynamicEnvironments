# Check U/S/D safety priority and path termination for the reflex policy.
# Run python -m unittest -v anticipate.tests.test_reflex. Uses hand-built lane maps and mocks
# forecast availability.
# Covers anticipate/reflex.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67.

"""Exercise reflex priorities and stopping behavior with hand-made lane maps.

Run python -m unittest -v anticipate.tests.test_reflex from the repo root.
"""

import unittest
from unittest.mock import patch

from anticipate.reflex import reflex_move, reflex_path


def _free(K):
    return {lane: [False] * K for lane in range(1, 9)}


def _path(y, danger, K):
    with patch("anticipate.reflex.danger_map", return_value=danger):
        return reflex_path({"state": {"player_states": y}}, K)


class ReflexTests(unittest.TestCase):
    def test_all_free_climbs(self):
        self.assertEqual(_path(0, _free(3), 3), {
            "moves": ["U", "U", "U"], "heights": [0, 1, 2, 3],
            "hazard_in": None, "ends": "horizon",
        })

    def test_above_blocked_stays(self):
        danger = _free(1)
        danger[4][0] = True
        self.assertEqual(reflex_move(3, danger, 0), "S")

    def test_above_and_current_blocked_moves_down(self):
        danger = _free(1)
        danger[3][0] = danger[4][0] = True
        self.assertEqual(reflex_move(3, danger, 0), "D")

    def test_all_destinations_blocked_at_turn_three(self):
        danger = _free(5)
        for lane in (2, 3, 4):
            danger[lane][2] = True
        self.assertEqual(_path(1, danger, 5), {
            "moves": ["U", "U"], "heights": [1, 2, 3],
            "hazard_in": 3, "ends": "hazard",
        })

    def test_reaching_lane_nine_ends_at_goal(self):
        self.assertEqual(_path(8, _free(3), 3), {
            "moves": ["U"], "heights": [8, 9],
            "hazard_in": None, "ends": "goal",
        })

    def test_on_starting_shoulder_with_above_blocked_stays(self):
        danger = _free(1)
        danger[1][0] = True
        self.assertEqual(reflex_move(0, danger, 0), "S")


if __name__ == "__main__":
    unittest.main()

# Check observation-only worksheet truth against hand-calculated traffic rules and real simulator
# transitions.
# Run python -m unittest discover -s age_study/worksheet/tests -p test_answer_key.py -v. Uses
# synthetic boards and 20 saved training starts.
# Covers age_study/worksheet/answer_key.py, age_study/worksheet/check_answer_key.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65.

"""Test Freeway worksheets with handmade boards and saved TRAIN snapshots.

Run python -m unittest discover -s age_study/worksheet/tests -v.
Inputs: in-memory observations and the first 20 TRAIN records in snapshots.jsonl.
Output: unittest results. Runs locally without GPU, network, or model calls.
"""

from itertools import islice
import unittest

from age_study.common import make_env, step_outcome
from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.check_answer_key import MOVES, SNAPSHOTS_PATH, load_snapshots


def board(lane, *cars):
    return {"state": {"player_states": lane, "car_states": cars}}


class AnswerKeyTests(unittest.TestCase):
    def test_moves_into_collision(self):
        worksheet = true_worksheet(board(2, (3, -4, "right", 4, 11)))
        self.assertEqual(worksheet["U"], {
            "lane": 3,
            "cars": [{"span_now": [-23, -12], "span_next": [-11, 0], "covers_zero": True}],
            "safety": "UNSAFE",
        })
        self.assertEqual(worksheet["S"]["safety"], "SAFE")

    def test_safe_when_a_car_leaves_the_crossing(self):
        worksheet = true_worksheet(board(2, (3, 0, "left", 24, 23)))
        self.assertEqual(worksheet["U"]["cars"][0]["span_next"], [-24, -1])
        self.assertEqual(worksheet["U"]["safety"], "SAFE")

    def test_wrap_on_following_turn_and_keeps_unwrapped_body(self):
        crossing = true_worksheet(board(2, (3, 48, "right", 24, 23)))["U"]["cars"][0]
        wrapped = true_worksheet(board(2, (3, 72, "right", 24, 23)))["U"]["cars"][0]
        self.assertEqual(crossing["span_next"], [49, 72])
        self.assertEqual(wrapped["span_next"], [-71, -48])

    def test_clamps_both_boundaries(self):
        bottom = true_worksheet(board(0))
        top = true_worksheet(board(9))
        self.assertEqual([bottom[move]["lane"] for move in MOVES], [1, 0, 0])
        self.assertEqual([top[move]["lane"] for move in MOVES], [9, 9, 8])
        self.assertEqual(true_worksheet(board(8))["U"]["safety"], "SAFE")

    def test_agrees_with_simulator_on_twenty_train_snapshots(self):
        train = (row for row in load_snapshots(SNAPSHOTS_PATH) if row["split"].lower() == "train")
        snapshots = list(islice(train, 20))
        self.assertEqual(len(snapshots), 20)
        for index, snapshot in enumerate(snapshots):
            env, _ = make_env(snapshot["difficulty"], snapshot["seed"], snapshot["prefix"])
            worksheet = true_worksheet(snapshot["observation"])
            for move in MOVES:
                with self.subTest(snapshot=index, move=move):
                    _, collided, _, _ = step_outcome(env, move)
                    self.assertEqual(worksheet[move]["safety"], "UNSAFE" if collided else "SAFE")


if __name__ == "__main__":
    unittest.main()

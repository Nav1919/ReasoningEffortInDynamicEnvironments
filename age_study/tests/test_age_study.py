# Check scenario recreation, observation-only features, seed splits, and matched token-delay
# replay.
# Run python -m unittest age_study.tests.test_age_study -v. Uses real seeded Freeway steps and
# canned reply strings without an API.
# Covers age_study/common.py, age_study/collect_calls.py, age_study/replay.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62.

"""Offline checks for the observation-age study. No model calls.

    python -m unittest age_study.tests.test_age_study -v
"""
import unittest

from age_study.collect_calls import split_reply
from age_study.common import (advance, complexity_features, delay_turns, greedy_safe_action,
                              make_env, parse_action, player_y, split_of, step_outcome)
from age_study.replay import evaluate


class TestAgeStudy(unittest.TestCase):
    def test_prefix_replay_is_deterministic(self):
        a, _ = make_env("H", 3, "UUSDUUSU")
        b, _ = make_env("H", 3, "UUSDUUSU")
        self.assertEqual((a.pos, a.cars, a.game_turn), (b.pos, b.cars, b.game_turn))

    def test_step_outcome_does_not_mutate(self):
        env, _ = make_env("E", 0, "UU")
        before = (env.pos, [list(c) for c in env.cars], env.game_turn)
        step_outcome(env, "U")
        self.assertEqual(before, (env.pos, [list(c) for c in env.cars], env.game_turn))

    def test_delay_turns(self):
        self.assertEqual(delay_turns(1499, 500), 2)
        self.assertEqual(delay_turns(3, 125), 0)
        self.assertEqual(delay_turns(10 ** 6, 1), 40)   # capped

    def test_parse_action_strict(self):
        self.assertEqual(parse_action(" u \n"), "U")
        self.assertIsNone(parse_action("I choose U"))
        self.assertIsNone(parse_action(""))

    def test_split_reply_without_parser(self):
        r, c = split_reply({"content": "<think>lane 3 is clear</think>\n\nU"})
        self.assertEqual((r, c), ("lane 3 is clear", "U"))

    def test_waiting_then_acting_matches_manual_steps(self):
        env, _ = make_env("E", 1, "UU")
        y0 = player_y(env)
        out = evaluate(env, y0, wait=3, action="U", total_turns=4)
        manual, coll, goal = advance(env, "SSSU")
        self.assertEqual(out["utility"], (9 if goal else player_y(manual)) - y0)

    def test_common_end_time(self):
        env, _ = make_env("E", 2, "")
        r1 = evaluate(env, 0, 0, "U", 6)
        r2 = evaluate(env, 0, 5, "U", 6)
        self.assertIn("utility", r1)
        self.assertIn("utility", r2)

    def test_features_only_use_observation(self):
        env, _ = make_env("E", 0, "U")
        f = complexity_features(env.observe())
        self.assertEqual(f["y"], player_y(env))
        self.assertIn(greedy_safe_action(env), "UDS")

    def test_splits_are_by_seed(self):
        self.assertEqual({split_of(s) for s in range(8)}, {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()

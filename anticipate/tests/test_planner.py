# Check hazard margins, plan grammar, cache behavior, projected observations, and offline planner
# grading.
# Run python -m unittest -v anticipate.tests.test_planner. Uses crafted replies, fake tokenizer,
# and real simulator reconstruction from saved starts.
# Covers anticipate/planner.py, anticipate/check_planner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67.

"""Check planning timing, parsing, caching, projected observations, and prompts.

Run python -m unittest -v anticipate.tests.test_planner from the repository
root. The fake checker exercises the shared generation path separately.
"""

import unittest

from age_study.common import build_prompt, make_env, plain, step_outcome
from anticipate.check_forecast import load_snapshots
from anticipate.check_planner import _FakeTokenizer, _grade, _run_case
from anticipate.planner import (
    PlanCache, landing_state, parse_plan, plan_prompt, plan_safe_by_forecast,
    should_start, thinking_turns, warning_text,
)
from anticipate.reflex import reflex_path


class PlannerTests(unittest.TestCase):
    def test_should_start_requires_time_strictly_beyond_the_margin(self):
        self.assertEqual(thinking_turns(0, 1000), 0)
        self.assertEqual(thinking_turns(1000, 1000), 1)
        self.assertEqual(thinking_turns(1001, 1000), 2)
        self.assertFalse(should_start(None, 1000, 1000))
        self.assertFalse(should_start(1, 1000, 1000))
        self.assertFalse(should_start(2, 1000, 1000))
        self.assertTrue(should_start(3, 1000, 1000))
        self.assertFalse(should_start(3, 1001, 1000))
        self.assertTrue(should_start(3, 1001, 1000, margin=0))

    def test_parse_last_plan_with_fences_and_extra_spaces(self):
        text = "Plan: D D D\nHere is my plan\n```text\n  Plan:  U \t S  D  \n```\n"
        self.assertEqual(parse_plan(text, 3), ["U", "S", "D"])
        self.assertEqual(parse_plan("```Plan: U D```", 2), ["U", "D"])
        self.assertEqual(parse_plan("Plan: SSU", 3), ["S", "S", "U"])
        self.assertIsNone(parse_plan("Plan: U D\nPlan: oops", 2))

    def test_parse_rejects_wrong_length_extra_text_and_lowercase(self):
        for text in ("Plan: U", "Plan: U S D", "Plan: U D then", "Plan: u d",
                     "My Plan: U D", "plan: U D", None):
            with self.subTest(text=text):
                self.assertIsNone(parse_plan(text, 2))

    def test_cache_store_get_clear_and_replace(self):
        cache = PlanCache()
        cache.store(12, ["U", "D", "S"])
        self.assertIsNone(cache.get(11))
        self.assertEqual(cache.get(12), "U")
        self.assertEqual(cache.get(14), "S")
        self.assertIsNone(cache.get(15))
        logged = cache.pending()
        self.assertEqual(logged, {12: "U", 13: "D", 14: "S"})
        logged.clear()
        self.assertEqual(cache.get(13), "D")
        cache.store(14, ["U"])
        self.assertIsNone(cache.get(13))
        cache.clear()
        self.assertIsNone(cache.get(14))
        self.assertEqual(cache.pending(), {})

    def test_landing_state_matches_simulator_board(self):
        snapshot = load_snapshots()[0]
        observation = snapshot["observation"]
        path = reflex_path(observation)
        landing = landing_state(observation, path, 2)
        self.assertEqual(landing["state"]["player_states"], path["heights"][2])
        self.assertEqual(landing["game_turn"], observation["game_turn"] + 2)
        self.assertEqual(landing["state"]["game_turn"], landing["game_turn"])
        self.assertEqual(observation["game_turn"], snapshot["turn"])
        env, _ = make_env(snapshot["difficulty"], snapshot["seed"], snapshot["prefix"])
        for move in path["moves"][:2]:
            env, collided, _, _ = step_outcome(env, move)
            self.assertFalse(collided)
        self.assertEqual(landing, plain(env.observe()))
        self.assertEqual(landing_state(observation, path, 0), observation)

    def test_variants_preserve_board_and_have_one_answer_format(self):
        snapshot = next(s for s in load_snapshots() if s["id"] == "E-s1-t17-31")
        observation = snapshot["observation"]
        landing = landing_state(observation, reflex_path(observation), 1)
        base = build_prompt(landing, thinking=True)
        board = base.replace(
            "Choose U, D, or S.", "Plan a sequence of moves, one per turn, each U, D, or S.",
        ).replace(
            "The final answer must be exactly one letter: U, D, or S.\n", "",
        ).replace(
            "\nDo not add any other word or punctuation to the final answer.", "",
        )
        for variant in "ABC":
            with self.subTest(variant=variant):
                prompt = plan_prompt(landing, 1000, 5, variant=variant)
                self.assertTrue(prompt.startswith(board + "\n\nFORECAST\n"))
                ending = prompt[len(board):]
                self.assertEqual(ending.count("End with exactly one line: Plan:"), 1)
                self.assertNotIn("exactly one letter", prompt)
                self.assertNotIn("Choose U, D, or S.", prompt)
                self.assertIn("will face 1 turn from now", ending)
                self.assertTrue(ending.endswith("Plan: X X X X X   (each X is U, S, or D)"))
                self.assertEqual("Turn i: blocked lanes near you:" in ending, variant == "C")

    def test_warning_matches_landing_prompt_for_each_variant(self):
        snapshot = next(s for s in load_snapshots() if s["id"] == "E-s1-t17-31")
        observation = snapshot["observation"]
        path = reflex_path(observation)
        landing = landing_state(observation, path, 1)
        for variant in "ABC":
            with self.subTest(variant=variant):
                prompt = plan_prompt(landing, 1000, 5, variant=variant)
                block = prompt.split("\n\nWARNING\n")[1].split("\n\n")[0]
                self.assertEqual(warning_text(landing, variant), "WARNING\n" + block)
        full = warning_text(landing, "A")
        self.assertEqual(full, warning_text(landing, "C"))
        self.assertIn("would play: U, U, S.", full)
        self.assertIn("- U into lane 3: hit by the block spanning", full)
        self.assertIn("- S in lane 2: hit by the block spanning", full)
        self.assertIn("- D into lane 1: hit by the block spanning", full)
        immediate = landing_state(observation, path, 4)
        self.assertIn("1 move after this board", warning_text(immediate, "B"))
        self.assertEqual(warning_text({"state": {"player_states": 8, "car_states": []}}, "A"), "")

    def test_simulator_grade_resumes_reflex_and_checks_best_height(self):
        snapshot = load_snapshots()[0]
        observation = snapshot["observation"]
        result = _grade(snapshot, [], observation, ["U"], 3)
        self.assertTrue(result["avoided_trap"])
        self.assertTrue(result["reflex_used_after"])
        self.assertEqual(result["plan_moves_played"], 1)
        self.assertEqual(result["reflex_moves_after"], 2)
        self.assertEqual(result["height_at_deadline"], 3)
        self.assertEqual(result["best_height"], 3)
        self.assertEqual(result["height_vs_best"], 1.0)

    def test_planner_reports_force_close_answer_budget(self):
        snapshot = next(s for s in load_snapshots() if s["id"] == "E-s1-t17-31")
        path = reflex_path(snapshot["observation"])
        forced = _run_case(snapshot, path, "C", 1000, 0, None, _FakeTokenizer(), "test")
        natural = _run_case(snapshot, path, "C", 1000, 1, None, _FakeTokenizer(), "test")
        self.assertTrue(forced["cap_hit"])
        self.assertGreaterEqual(forced["force_close_answer_max_tokens"], 300)
        self.assertIsNone(natural["force_close_answer_max_tokens"])

    def test_forecast_reports_zero_based_crash_and_stops_at_goal(self):
        observation = {"state": {"player_states": 0, "car_states": [[1, -12, "right", 12, 11]]}}
        self.assertEqual(plan_safe_by_forecast(observation, ["U"]), (False, 0))
        self.assertEqual(plan_safe_by_forecast(observation, ["S", "U"]), (True, None))
        observation["state"]["player_states"] = 8
        self.assertEqual(plan_safe_by_forecast(observation, ["U", "D"]), (True, None))


if __name__ == "__main__":
    unittest.main()

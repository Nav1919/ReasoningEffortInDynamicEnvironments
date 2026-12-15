"""Check the two Think Earlier ablations offline: prompts, triggers, timing, grid.

Run python -m unittest -v anticipate.tests.test_ablation from the repo root.
"""

import hashlib
import json
import unittest
from unittest.mock import Mock, patch

from anticipate.check_forecast import load_snapshots
from anticipate.check_planner import FORCE_PLAN
from anticipate.conditions import PERIODIC_MOVES, Condition, FakeModel, ModelReply, VLLMModel
from anticipate.planner import landing_state, plan_prompt, thinking_turns
from anticipate.play import play
from anticipate.reflex import reflex_path
from anticipate.run_experiment import ABLATION_ARMS, ablation_cases

# sha256 over plan_prompt(landing board) for the first 20 hazard snapshots by id,
# B in (1000, 2000), variants A-C, computed with the planner at commit 7500e1a
# (the completed study). The ablation work must not change Think Earlier's prompt.
LANDING_PROMPT_SHA256 = "2540a350984c26707c8fba8d81c959969043ea5ca32419dee94589f615238cec"


def _hazard_rows():
    rows = [r for r in load_snapshots() if reflex_path(r["observation"])["hazard_in"] is not None]
    return sorted(rows, key=lambda r: r["id"])


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshots = load_snapshots()
        cls.trap = next(row for row in cls.snapshots if row["id"] == "E-s1-t17-31")

    def test_think_earlier_prompt_is_unchanged(self):
        digest = hashlib.sha256()
        for row in _hazard_rows()[:20]:
            obs = row["observation"]
            path = reflex_path(obs)
            for B in (1000, 2000):
                lead = thinking_turns(B, 1000)
                if lead >= len(path["heights"]):
                    continue
                landing = landing_state(obs, path, lead)
                for variant in "ABC":
                    digest.update(plan_prompt(landing, B, 5, land_in=lead, variant=variant).encode())
        self.assertEqual(digest.hexdigest(), LANDING_PROMPT_SHA256)

    def test_nowboard_triggers_and_times_exactly_like_think_earlier(self):
        for row in self.snapshots:
            obs = row["observation"]
            path = reflex_path(obs)
            for speed, B in ((1000, 1000), (1000, 2000), (250, 1000)):
                with self.subTest(snapshot=row["id"], speed=speed, B=B):
                    full = Condition("anticipatory", B, "C").request(obs, path, speed, 5)
                    now = Condition("anticipatory_nowboard", B, "C").request(obs, path, speed, 5)
                    self.assertEqual(full is None, now is None)
                    if full is not None:
                        self.assertEqual((now.intended_turn, now.n_moves, now.budget),
                                         (full.intended_turn, full.n_moves, full.budget))

    def test_nowboard_prompt_shows_the_current_board_and_states_the_delay(self):
        obs = self.trap["observation"]
        path = reflex_path(obs)
        full = Condition("anticipatory", 1000, "C").request(obs, path, 1000, 0)
        now = Condition("anticipatory_nowboard", 1000, "C").request(obs, path, 1000, 0)
        lead = thinking_turns(1000, 1000)
        landing = landing_state(obs, path, lead)
        # The board is embedded as JSON, so compare the serialized car lists.
        now_cars = json.dumps(obs["state"]["car_states"])
        landing_cars = json.dumps(landing["state"]["car_states"])
        self.assertNotEqual(now_cars, landing_cars)
        self.assertIn(now_cars, now.prompt)
        self.assertNotIn(landing_cars, now.prompt)
        self.assertIn(landing_cars, full.prompt)
        self.assertNotIn(now_cars, full.prompt)
        self.assertIn(f"first planned move is played {lead} turn from now", now.prompt)
        self.assertNotIn("exactly what you will face", now.prompt)
        self.assertEqual(now.prompt, plan_prompt(obs, 1000, now.n_moves, land_in=lead,
                                                 variant="C", board="now"))

    def test_nowboard_plan_lands_on_the_same_turns_as_think_earlier(self):
        def reply(request):
            return ModelReply("Plan: " + " ".join("D" * request.n_moves), 1000)

        traces = {}
        for name in ("anticipatory", "anticipatory_nowboard"):
            rows = play(Condition(name, 1000), self.trap, "frozen", 1000, 8, 1, model=reply)
            traces[name] = [(row["source"], row["action"]) for row in rows]
            self.assertEqual(rows[0]["job"]["intended_turn"], rows[0]["turn"] + 1)
        self.assertEqual(traces["anticipatory"], traces["anticipatory_nowboard"])
        self.assertEqual([s for s, _ in traces["anticipatory"]], ["reflex"] + ["plan"] * 5 + ["reflex"] * 2)

    def test_periodic_plans_without_a_hazard_on_the_forecast_board(self):
        found = 0
        for row in self.snapshots:
            obs = row["observation"]
            path = reflex_path(obs)
            lead = thinking_turns(1000, 1000)
            if path["hazard_in"] is not None or lead >= len(path["heights"]) or path["heights"][lead] == 9:
                continue
            found += 1
            self.assertIsNone(Condition("anticipatory", 1000, "C").request(obs, path, 1000, 3))
            request = Condition("anticipatory_periodic", 1000, "C").request(obs, path, 1000, 3)
            self.assertEqual((request.intended_turn, request.n_moves), (3 + lead, PERIODIC_MOVES))
            landing = landing_state(obs, path, lead)
            self.assertEqual(request.prompt, plan_prompt(landing, 1000, PERIODIC_MOVES,
                                                         land_in=lead, variant="C"))
        self.assertGreater(found, 0)

    def test_periodic_skips_when_the_landing_turn_is_unreachable(self):
        condition = Condition("anticipatory_periodic", 1000, "C")
        obs = self.trap["observation"]
        self.assertIsNone(condition.request(obs, {"hazard_in": 1, "heights": [4], "moves": []}, 1000, 0))
        self.assertIsNone(condition.request(obs, {"hazard_in": None, "heights": [8, 9], "moves": ["U"]}, 1000, 0))

    def test_periodic_replans_as_soon_as_a_plan_ends(self):
        rows = play(Condition("anticipatory_periodic", 1000), {"difficulty": "E", "seed": 0},
                    "live", 1000, 30, 0, model=FakeModel())
        calls = [row["turn"] for row in rows if row["job"]]
        self.assertGreater(len(calls), 1)
        for first, second in zip(calls, calls[1:]):
            self.assertGreaterEqual(second - first, 1 + PERIODIC_MOVES)

    def test_real_adapter_uses_plan_force_close_for_both_ablations(self):
        for name in ("anticipatory_nowboard", "anticipatory_periodic"):
            with self.subTest(name=name):
                record = dict(content="Plan: U", total_tokens=10, calls=2, prompt_tokens=5, error=None)
                with patch("anticipate.conditions.tokenizer"), \
                        patch("anticipate.conditions.generate_variant", return_value=record) as gen:
                    request = Condition(name, 1000, "C").request(
                        self.trap["observation"], reflex_path(self.trap["observation"]), 1000, 0)
                    if request is None:
                        continue
                    VLLMModel("http://fake.invalid/v1")(request)
                self.assertIs(gen.call_args.kwargs["force_close"], FORCE_PLAN)
                self.assertEqual(gen.call_args.kwargs["thinking_budget"], 1000)

    def test_ablation_grid_is_the_12_final_live_games_per_arm(self):
        grid = [config for config, _, _ in ablation_cases(backend="fake", variant="C")]
        self.assertEqual(len(grid), 12 * len(ABLATION_ARMS))
        self.assertEqual({c["condition"] for c in grid}, set(ABLATION_ARMS))
        self.assertEqual({c["seed"] for c in grid}, set(range(2, 8)))
        self.assertEqual({(c["mode"], c["speed"], c["B"], c["variant"], c["max_turns"]) for c in grid},
                         {("live", 1000, 1000, "C", 100)})
        subset = list(ablation_cases(backend="fake", variant="C", arms=["anticipatory_nowboard"]))
        self.assertEqual(len(subset), 12)
        with self.assertRaises(ValueError):
            list(ablation_cases(backend="fake", variant="C", arms=["instant"]))


if __name__ == "__main__":
    unittest.main()

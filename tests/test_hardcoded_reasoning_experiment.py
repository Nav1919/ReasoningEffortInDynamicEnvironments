# Validate decision_model_experiments/hardcoded_reasoning_experiment.py.
# Scripted actors and environments plus the saved summary JSON check pressure budgets,
#   mismatch stopping, and output rows.
# Run: python -m unittest discover -s tests -p test_hardcoded_reasoning_experiment.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/60

# Offline checks for the hardcoded-reasoning ceiling run.
# They stub the actor and the environment and do not call Ollama.
import json
import tempfile
import unittest
from pathlib import Path

from decision_model_experiments.experiment_runner import REVEALED_REASONING_LABEL
from decision_model_experiments.hardcoded_reasoning_experiment import (
    DEFAULT_TRACES,
    build_hardcoded_context,
    load_trace_document,
    render_player_y_svg,
    run_experiment,
    run_pressure,
)


def _observation(player_y):
    return {
        "state_string": "P",
        "game_turn": player_y,
        "state": {"player_states": player_y, "car_states": [], "game_turn": player_y},
    }


class ScriptEnv:
    """Reset to y=0 and advance one scripted row per applied action."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.index = 0
        self.stepped = []

    def reset(self):
        self.index = 0
        self.stepped = []
        return _observation(self.rows[0]), False

    def step(self, action):
        self.stepped.append(action)
        self.index += 1
        done = self.index >= len(self.rows) - 1
        return _observation(self.rows[self.index]), done, 90.0, False


class ScriptActor:
    def __init__(self, actions, source="actor"):
        self.actions = list(actions)
        self.source = source
        self.contexts = []
        self.last_action_source = None
        self.last_result = None

    def act(self, context, current_y, goal_y=9):
        self.contexts.append(context)
        self.last_action_source = self.source
        action = self.actions.pop(0)
        return action


def _moves(*actions):
    return [
        {"turn": index + 1, "expected_action": action, "reasoning": f"lane check {index + 1}"}
        for index, action in enumerate(actions)
    ]


class HardcodedReasoningTests(unittest.TestCase):
    def test_saved_summaries_match_their_time_pressure(self):
        document = load_trace_document(DEFAULT_TRACES)
        self.assertEqual(document["time_pressures_descending"], [256, 128, 64, 32, 16, 8])
        self.assertEqual(document["reference_actions"][3], "D")
        self.assertEqual(document["reference_actions"][7], "S")

    def test_context_uses_the_observer_revealed_reasoning_label(self):
        context = build_hardcoded_context("lane 1 misses x=0", _observation(0))
        self.assertIn(REVEALED_REASONING_LABEL, context)
        self.assertIn("lane 1 misses x=0", context)
        self.assertIn('"player_states": 0', context)

    def test_pressure_stops_at_the_first_different_letter_and_does_not_step(self):
        env = ScriptEnv([0, 1, 2])
        actor = ScriptActor(["U", "D"])
        result = run_pressure(env, actor, _moves("U", "U"), time_pressure=8)
        self.assertEqual(env.stepped, ["U"])
        self.assertEqual(result["matched_turns"], 1)
        self.assertIn("actor D != reference U", result["stop_reason"])
        self.assertEqual(
            [(point["turn"], point["player_y"], point["stopped"]) for point in result_points(result)],
            [(0, 0, False), (1, 1, False), (2, 1, True)],
        )
        self.assertEqual(len(actor.contexts), 2)

    def test_crossing_records_y9_when_freeway_returns_an_empty_terminal_observation(self):
        class GoalEnv(ScriptEnv):
            def step(self, action):
                self.stepped.append(action)
                return {}, True, 86.0, False

        result = run_pressure(GoalEnv([8]), ScriptActor(["U"]), _moves("U"), time_pressure=8)
        self.assertEqual(result["steps"][0]["player_y_after"], 9)
        self.assertTrue(result["completed_reference"])

    def test_fallback_s_does_not_count_as_the_reference_stay(self):
        env = ScriptEnv([5, 5])
        actor = ScriptActor(["S"], source="fallback")
        result = run_pressure(env, actor, _moves("S"), time_pressure=8)
        self.assertEqual(env.stepped, [])
        self.assertFalse(result["steps"][0]["matched"])
        self.assertIn("not a letter", result["stop_reason"])

    def test_each_pressure_restarts_and_a_mismatch_does_not_cancel_the_next(self):
        made = []

        def make_env(seed):
            made.append(seed)
            return ScriptEnv([0, 1, 2, 3])

        def actor_for_pressure(pressure):
            if pressure == 256:
                return ScriptActor(["D"])
            return ScriptActor(["U", "U"])

        document = {
            "source_log": "logs/reasoning_actor_seed0_2.json",
            "source_seed": 0,
            "source_model": "qwen3:8b",
            "time_pressures_descending": [256, 8],
            "by_time_pressure": {
                "256": _moves("U"),
                "8": _moves("U", "U"),
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            summary = run_experiment(document, make_env, actor_for_pressure, directory)
            self.assertEqual(made, [0, 0])
            self.assertEqual(summary["runs"][0]["time_pressure"], 256)
            self.assertTrue(summary["runs"][0]["stopped"])
            self.assertEqual(summary["runs"][1]["matched_turns"], 2)
            figure = Path(directory, "figures", "player_y_by_time_pressure.svg").read_text(
                encoding="utf-8",
            )
            self.assertIn('data-time-pressure="256"', figure)
            self.assertIn('data-time-pressure="8"', figure)
            self.assertIn('stroke="#0072B2"', figure)
            self.assertIn('stroke="#D55E00"', figure)
            self.assertIn('data-stopped="true"', figure)
            saved = json.loads(Path(directory, "pressure_8.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["matched_turns"], 2)

    def test_plot_colors_each_time_pressure(self):
        runs = [
            {
                "time_pressure": 256,
                "stopped": False,
                "steps": [],
                "points": [
                    {"turn": 0, "player_y": 0, "matched": True, "stopped": False},
                    {"turn": 1, "player_y": 1, "matched": True, "stopped": False},
                ],
            },
            {
                "time_pressure": 8,
                "stopped": True,
                "steps": [{"turn": 1, "matched": False}],
                "points": [
                    {"turn": 0, "player_y": 0, "matched": True, "stopped": False},
                    {"turn": 1, "player_y": 0, "matched": False, "stopped": True},
                ],
            },
        ]
        figure = render_player_y_svg(runs, seed=0)
        self.assertIn("Player y across turns (seed 0)", figure)
        self.assertIn('data-player-y="1"', figure)
        self.assertIn("256 matched", figure)
        self.assertIn("8 stopped at turn 1", figure)


def result_points(result):
    from decision_model_experiments.hardcoded_reasoning_experiment import player_y_points
    return player_y_points(result)


if __name__ == "__main__":
    unittest.main()

# Validate decision_model_experiments/actor_agent.py.
# Prompt parity, legal actions, raw failures, and Stay fallback use mocked transport
#   responses.
# Run: python -m unittest discover -s tests -p test_actor_agent.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57

# Offline checks for the actor prompt, strict parse, and fallback S.
# They stub the model client and do not call Ollama.
import inspect
import unittest

from decision_model_experiments.actor_agent import (
    FALLBACK_ACTION,
    ActorAgent,
    build_actor_prompt,
)
from decision_model_experiments.models import (
    GenerationResult,
    ModelClient,
    ModelConfig,
)


SAMPLE_CONTEXT = "lane 1 is empty; player_states is 0"


def _actor(post_json_fn, **kwargs):
    client = ModelClient(ModelConfig(), post_json_fn=post_json_fn)
    return ActorAgent(client, **kwargs)


class ActorPromptTests(unittest.TestCase):
    def test_prompt_includes_context_and_asks_for_an_action_letter(self):
        prompt = build_actor_prompt(SAMPLE_CONTEXT, current_y=0)
        self.assertIn(SAMPLE_CONTEXT, prompt)
        self.assertTrue(prompt.startswith(
            "The ultimate goal is to reach y=9 by making forward progress. You are at y=0."
        ))
        self.assertIn("take that advice into account", prompt)
        self.assertIn("How to read the JSON", prompt)
        self.assertIn("Positive head_x is to the right of the player", prompt)
        self.assertIn("In state_string the first line is y=9 and the last line is y=0", prompt)
        self.assertNotIn("You are currently at 9", prompt)
        self.assertNotIn("starting from y=0", prompt)
        self.assertIn("U is the only move that gains a lane toward y=9", prompt)
        self.assertIn("D spends one lane of that progress to get out of the way", prompt)
        self.assertIn("U increases y by 1", prompt)
        self.assertIn("D decreases y by 1", prompt)
        self.assertIn("S leaves y unchanged", prompt)
        self.assertIn("state.player_states is the player's current y", prompt)
        self.assertIn("[lane_y, head_x, direction, speed, length]", prompt)
        self.assertIn(
            "Use the JSON to see where each block will go in the future, and base the decision on that",
            prompt,
        )
        self.assertIn("Choose U, D, or S", prompt)
        self.assertNotIn("highest score possible", prompt)
        self.assertNotIn("context_mode", prompt)
        self.assertNotIn("Write reasoning only", prompt)
        self.assertNotIn("do not choose an action letter", prompt)

    def test_prompt_does_not_name_experimental_modes(self):
        instructions = build_actor_prompt("lane 1 is empty", current_y=4).split("Context:")[0]
        self.assertIn(
            "The ultimate goal is to reach y=9 by making forward progress. You are at y=4.",
            instructions,
        )
        self.assertNotIn("You are at y=9", instructions)
        for mode_name in ("reasoning", "observation", "both"):
            self.assertNotIn(mode_name, instructions)


class ActorActTests(unittest.TestCase):
    def test_act_does_not_take_context_mode(self):
        self.assertEqual(
            list(inspect.signature(ActorAgent.act).parameters),
            ["self", "context", "current_y", "goal_y"],
        )
        self.assertNotIn("context_mode", inspect.signature(ActorAgent.__init__).parameters)

    def test_act_calls_systemone_for_u_d_or_s(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["endpoint"] = endpoint
            captured["payload"] = payload
            return {
                "model": payload["model"],
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "U",
                        "probabilities": {"U": 0.8, "D": 0.1, "S": 0.1},
                        "confidence": 0.5,
                    },
                },
                "usage": {"input_tokens": 12, "output_tokens": 0},
            }

        actor = _actor(fake_post, max_tokens=8)
        action = actor.act(SAMPLE_CONTEXT, current_y=0)
        payload = captured["payload"]
        criteria = payload["questions"]["action"]["criteria"]
        self.assertEqual(action, "U")
        self.assertEqual(actor.last_action_source, "actor")
        self.assertEqual(captured["endpoint"], "systemone")
        self.assertEqual(payload["model"], "d1")
        self.assertNotIn("think", payload)
        self.assertNotIn("options", payload)
        self.assertEqual(set(criteria), {"U", "D", "S"})
        self.assertIn(SAMPLE_CONTEXT, payload["state"])
        self.assertTrue(payload["state"].startswith(
            "The ultimate goal is to reach y=9 by making forward progress. You are at y=0."
        ))
        self.assertIn("Choose U, D, or S", payload["state"])
        self.assertIsInstance(actor.last_result, GenerationResult)
        self.assertEqual(actor.last_result.content, "U")
        self.assertFalse(actor.last_result.think)
        self.assertIsNone(actor.last_result.error)

    def test_prose_is_a_failure_plus_fallback_s(self):
        def fake_post(endpoint, payload):
            return {
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "Choose U",
                        "probabilities": {"Choose U": 1},
                        "confidence": 1,
                    },
                },
                "usage": {"input_tokens": 4, "output_tokens": 0},
            }

        actor = _actor(fake_post)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")
        self.assertEqual(actor.last_result.content, "Choose U")

    def test_truncated_output_is_a_failure_plus_fallback_s(self):
        def fake_post(endpoint, payload):
            return {"message": {"content": "U"}, "done_reason": "length"}

        actor = _actor(fake_post)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")

    def test_failed_request_is_kept_and_falls_back_to_s(self):
        def boom(endpoint, payload):
            raise TimeoutError("slow")

        actor = _actor(boom)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")
        self.assertEqual(actor.last_result.content, "")
        self.assertIsNone(actor.last_result.response)
        self.assertIn("TimeoutError", actor.last_result.error)


if __name__ == "__main__":
    unittest.main()

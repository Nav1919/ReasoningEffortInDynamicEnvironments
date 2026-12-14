# Validate decision_model_experiments/observer_agent.py.
# Mocked model responses verify board formatting, reasoning-only output, budget
#   settings, and retained failures.
# Run: python -m unittest discover -s tests -p test_observer_agent.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54

# Offline checks for the observer prompt and think() call.
# They stub the model client and do not call Ollama.
import copy
import unittest

from decision_model_experiments.models import (
    GenerationResult,
    ModelClient,
    ModelConfig,
)
from decision_model_experiments.observer_agent import (
    ObserverAgent,
    build_observer_prompt,
    reasoning_trace,
)


SAMPLE_OBSERVATION = {
    "state_string": "BOARD_MARKER",
    "game_turn": 0,
    "state": {"player_states": 0, "car_states": []},
}


def _observer(post_json_fn, max_tokens=8, **kwargs):
    client = ModelClient(ModelConfig(), post_json_fn=post_json_fn)
    return ObserverAgent(client, max_tokens=max_tokens, **kwargs)


class ObserverPromptTests(unittest.TestCase):
    def test_prompt_includes_observation_and_asks_for_reasoning_only(self):
        prompt = build_observer_prompt(SAMPLE_OBSERVATION)
        self.assertIn("BOARD_MARKER", prompt)
        self.assertIn('"player_states": 0', prompt)
        self.assertIn("do not choose an action letter", prompt)
        self.assertIn("Write reasoning only", prompt)
        self.assertIn("The objective is to CROSS", prompt)
        self.assertIn("Reason about making upward", prompt)
        self.assertIn("cut off when the token budget runs out", prompt)
        self.assertIn("read from the first word", prompt)
        self.assertIn("one moment of a changing environment", prompt)
        self.assertIn("reusable tips", prompt)
        self.assertIn("look several turns ahead", prompt)
        self.assertIn("do not name a next step", prompt)
        self.assertIn("do not tie the advice to the current head_x", prompt)
        self.assertIn("after the cars have moved", prompt)
        self.assertIn("first line is y=9", prompt)
        self.assertIn("last line is y=0", prompt)
        self.assertIn("Start with those reusable tips", prompt)
        self.assertNotIn("The token budget is", prompt)
        self.assertNotIn("Choose one action", prompt)
        self.assertNotIn("Return only U, D, or S", prompt)
        self.assertNotIn("The first sentence must say whether moving up", prompt)
        self.assertNotIn("Start with that next step", prompt)
        self.assertNotIn("name the deciding car", prompt)
        self.assertNotIn("Judge the next turn only", prompt)

    def test_prompt_states_the_token_budget_when_given(self):
        prompt = build_observer_prompt(SAMPLE_OBSERVATION, max_tokens=32)
        self.assertIn("The token budget is 32 tokens.", prompt)
        self.assertIn("reusable tips", prompt)
        self.assertNotIn("The first sentence must say whether moving up", prompt)

    def test_structured_board_drops_the_text_drawing_only(self):
        saved = copy.deepcopy(SAMPLE_OBSERVATION)
        full = build_observer_prompt(SAMPLE_OBSERVATION, board="full")
        structured = build_observer_prompt(SAMPLE_OBSERVATION, board="structured")
        self.assertIn("BOARD_MARKER", full)
        self.assertNotIn("BOARD_MARKER", structured)
        self.assertIn('"player_states": 0', structured)
        self.assertEqual(full.split("Observation:")[0], structured.split("Observation:")[0])
        self.assertEqual(SAMPLE_OBSERVATION, saved)


class ObserverThinkTests(unittest.TestCase):
    def test_think_calls_reasoning_model_with_budget_and_thinking_on(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["endpoint"] = endpoint
            captured["payload"] = payload
            return {
                "message": {"content": "lane 1 is clear", "thinking": "scan cars"},
                "done_reason": "stop",
                "eval_count": 4,
                "prompt_eval_count": 20,
            }

        observer = _observer(fake_post, max_tokens=10)
        text = observer.think(SAMPLE_OBSERVATION)
        payload = captured["payload"]
        self.assertEqual(text, "scan cars\nlane 1 is clear")
        self.assertEqual(captured["endpoint"], "chat")
        self.assertEqual(payload["think"], True)
        self.assertEqual(payload["options"]["num_predict"], 10)
        self.assertIn("BOARD_MARKER", payload["messages"][0]["content"])
        self.assertIn("do not choose an action letter", payload["messages"][0]["content"])
        self.assertIn("The token budget is 10 tokens.", payload["messages"][0]["content"])
        self.assertIn("read from the first word", payload["messages"][0]["content"])
        self.assertIsInstance(observer.last_result, GenerationResult)
        self.assertEqual(observer.last_result.content, "lane 1 is clear")
        self.assertEqual(observer.last_result.thinking, "scan cars")
        self.assertEqual(observer.last_result.output_tokens, 4)
        self.assertIsNone(observer.last_result.error)

    def test_truncated_thinking_is_used_when_content_is_empty(self):
        # Live Qwen with think on and a tiny x writes only into thinking.
        def fake_post(endpoint, payload):
            return {
                "message": {"content": "", "thinking": "Okay, let's try to figure out"},
                "done_reason": "length",
                "eval_count": 10,
            }

        observer = _observer(fake_post, max_tokens=10)
        text = observer.think(SAMPLE_OBSERVATION)
        self.assertEqual(text, "Okay, let's try to figure out")
        self.assertEqual(observer.last_result.content, "")
        self.assertEqual(observer.last_result.done_reason, "length")

    def test_think_returns_action_letters_as_plain_text(self):
        # The observer must not treat U as an environment action.
        def fake_post(endpoint, payload):
            return {"message": {"content": "U"}, "done_reason": "stop"}

        observer = _observer(fake_post)
        self.assertEqual(observer.think(SAMPLE_OBSERVATION), "U")
        self.assertEqual(observer.last_result.content, "U")

    def test_failed_request_is_kept(self):
        def boom(endpoint, payload):
            raise TimeoutError("slow")

        observer = _observer(boom)
        text = observer.think(SAMPLE_OBSERVATION)
        self.assertEqual(text, "")
        self.assertIsNone(observer.last_result.response)
        self.assertIn("TimeoutError", observer.last_result.error)


if __name__ == "__main__":
    unittest.main()

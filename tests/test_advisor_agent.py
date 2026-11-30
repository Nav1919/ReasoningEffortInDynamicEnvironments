# Offline checks for the advisor prompt and advise() call.
# They stub the model client and do not call Ollama.
import copy
import unittest

from decision_model_experiments.advisor_agent import (
    AdvisorAgent,
    build_advisor_prompt,
    final_advice,
)
from decision_model_experiments.models import GenerationResult, ModelClient, ModelConfig


SAMPLE_OBSERVATION = {
    "state_string": "BOARD_MARKER",
    "game_turn": 0,
    "state": {"player_states": 0, "car_states": []},
}


def _advisor(post_json_fn, max_tokens=8, **kwargs):
    client = ModelClient(ModelConfig(), post_json_fn=post_json_fn)
    return AdvisorAgent(client, max_tokens=max_tokens, **kwargs)


class AdvisorPromptTests(unittest.TestCase):
    def test_prompt_asks_for_advice_that_survives_a_state_change(self):
        prompt = build_advisor_prompt(SAMPLE_OBSERVATION)
        self.assertIn("BOARD_MARKER", prompt)
        self.assertIn('"player_states": 0', prompt)
        self.assertIn("do not choose an action letter", prompt)
        self.assertIn("only your final answer", prompt)
        self.assertIn("never a reasoning trace", prompt)
        self.assertIn("after the state changes", prompt)
        self.assertIn("plan several turns ahead", prompt)
        self.assertIn(
            "The ultimate goal is to reach y=9 by making forward progress.",
            prompt,
        )
        self.assertIn("Balance that progress against avoiding cars.", prompt)
        self.assertIn("It does not replace reaching y=9.", prompt)
        self.assertIn("How to read the observation JSON", prompt)
        self.assertIn("Positive head_x is to the right of the player", prompt)
        self.assertIn("first line is y=9 and the last line is y=0", prompt)
        self.assertIn(
            "Start the final answer with the goal and the rule for moving forward.",
            prompt,
        )
        self.assertNotIn("Start the final answer with those reusable warnings", prompt)
        self.assertIn("failure modes", prompt)
        self.assertIn("Cars wrap around the board", prompt)
        self.assertIn("Do not name a next step", prompt)
        self.assertNotIn("The token budget is", prompt)
        self.assertNotIn("Choose one action", prompt)
        self.assertNotIn("Return only U, D, or S", prompt)

    def test_prompt_states_the_token_budget_when_given(self):
        prompt = build_advisor_prompt(SAMPLE_OBSERVATION, max_tokens=32)
        self.assertIn("The token budget is 32 tokens", prompt)
        self.assertIn("final answer", prompt)

    def test_structured_board_drops_the_text_drawing_only(self):
        saved = copy.deepcopy(SAMPLE_OBSERVATION)
        full = build_advisor_prompt(SAMPLE_OBSERVATION, board="full")
        structured = build_advisor_prompt(SAMPLE_OBSERVATION, board="structured")
        self.assertIn("BOARD_MARKER", full)
        self.assertNotIn("BOARD_MARKER", structured)
        self.assertIn('"player_states": 0', structured)
        self.assertEqual(full.split("Observation:")[0], structured.split("Observation:")[0])
        self.assertEqual(SAMPLE_OBSERVATION, saved)


class AdvisorAdviseTests(unittest.TestCase):
    def test_advise_returns_the_final_answer_and_hides_the_trace(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["endpoint"] = endpoint
            captured["payload"] = payload
            return {
                "message": {
                    "content": "wait out the fast lane",
                    "thinking": "HIDDEN_REASONING_TRACE",
                },
                "done_reason": "stop",
                "eval_count": 6,
                "prompt_eval_count": 20,
            }

        advisor = _advisor(fake_post, max_tokens=10)
        text = advisor.advise(SAMPLE_OBSERVATION)
        payload = captured["payload"]
        self.assertEqual(text, "wait out the fast lane")
        self.assertNotIn("HIDDEN_REASONING_TRACE", text)
        self.assertEqual(captured["endpoint"], "chat")
        self.assertEqual(payload["think"], True)
        self.assertEqual(payload["options"]["num_predict"], 10)
        self.assertIn("The token budget is 10 tokens", payload["messages"][0]["content"])
        self.assertIsInstance(advisor.last_result, GenerationResult)
        self.assertEqual(advisor.last_result.content, "wait out the fast lane")
        self.assertEqual(advisor.last_result.thinking, "HIDDEN_REASONING_TRACE")
        self.assertIsNone(advisor.last_result.error)

    def test_thinking_off_requests_a_direct_answer(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["payload"] = payload
            return {"message": {"content": "gaps close with speed", "thinking": ""}}

        advisor = _advisor(fake_post, thinking=False)
        self.assertEqual(advisor.advise(SAMPLE_OBSERVATION), "gaps close with speed")
        self.assertEqual(captured["payload"]["think"], False)

    def test_empty_final_answer_does_not_substitute_the_trace(self):
        calls = []

        def fake_post(endpoint, payload):
            calls.append(payload["think"])
            if len(calls) == 1:
                return {
                    "message": {"content": "", "thinking": "only the hidden trace"},
                    "done_reason": "length",
                    "eval_count": 8,
                    "prompt_eval_count": 4,
                }
            return {
                "message": {"content": "", "thinking": "should stay hidden"},
                "done_reason": "stop",
                "eval_count": 2,
                "prompt_eval_count": 4,
            }

        advisor = _advisor(fake_post)
        self.assertEqual(advisor.advise(SAMPLE_OBSERVATION), "")
        self.assertEqual(calls, [True, False])
        self.assertEqual(advisor.last_result.thinking, "only the hidden trace")
        self.assertEqual(final_advice(advisor.last_result), "")

    def test_truncated_reasoning_is_followed_by_an_answer_call(self):
        calls = []

        def fake_post(endpoint, payload):
            calls.append(payload)
            if len(calls) == 1:
                return {
                    "message": {"content": "", "thinking": "plan cut off at First,"},
                    "done_reason": "length",
                    "eval_count": 64,
                    "prompt_eval_count": 20,
                }
            return {
                "message": {
                    "content": "wait out fast lanes; a wrap can reach x=0",
                    "thinking": "",
                },
                "done_reason": "stop",
                "eval_count": 12,
                "prompt_eval_count": 22,
            }

        advisor = _advisor(fake_post, max_tokens=64, thinking=True)
        text = advisor.advise(SAMPLE_OBSERVATION)
        self.assertEqual(text, "wait out fast lanes; a wrap can reach x=0")
        self.assertNotIn("plan cut off", text)
        self.assertEqual([payload["think"] for payload in calls], [True, False])
        self.assertEqual(calls[1]["options"]["num_predict"], 64)
        self.assertIn("Write only the final advice now.", calls[1]["messages"][0]["content"])
        self.assertEqual(advisor.last_result.thinking, "plan cut off at First,")
        self.assertEqual(advisor.last_result.content, text)
        self.assertEqual(advisor.last_result.output_tokens, 76)
        self.assertEqual(advisor.last_result.done_reason, "stop")

    def test_failed_request_is_kept(self):
        def boom(endpoint, payload):
            raise TimeoutError("slow")

        advisor = _advisor(boom)
        self.assertEqual(advisor.advise(SAMPLE_OBSERVATION), "")
        self.assertIsNone(advisor.last_result.response)
        self.assertIn("TimeoutError", advisor.last_result.error)


if __name__ == "__main__":
    unittest.main()

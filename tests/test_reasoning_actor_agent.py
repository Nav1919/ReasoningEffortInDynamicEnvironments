# Offline checks for the reasoning actor prompt, strict parse, and fallback S.
# They stub the model client and do not call Ollama.
import inspect
import unittest

from decision_model_experiments.models import (
    GenerationResult,
    ModelClient,
    ModelConfig,
)
from decision_model_experiments.reasoning_actor_agent import (
    ANSWER_MAX_TOKENS,
    DIRECT_ACTOR_MAX_TOKENS,
    FALLBACK_ACTION,
    REASONING_ACTOR_MAX_TOKENS,
    ReasoningActorAgent,
    build_reasoning_actor_prompt,
)


SAMPLE_CONTEXT = "lane 1 is empty; player_states is 0"


def _actor(post_json_fn, **kwargs):
    client = ModelClient(ModelConfig(), post_json_fn=post_json_fn)
    return ReasoningActorAgent(client, **kwargs)


def _chat(content, thinking="", done_reason="stop", eval_count=4):
    return {
        "message": {"content": content, "thinking": thinking},
        "done_reason": done_reason,
        "eval_count": eval_count,
        "prompt_eval_count": 6,
    }


class ReasoningActorPromptTests(unittest.TestCase):
    def test_prompt_uses_the_actor_board_reading_and_asks_for_one_letter(self):
        prompt = build_reasoning_actor_prompt(SAMPLE_CONTEXT, current_y=0)
        self.assertIn(SAMPLE_CONTEXT, prompt)
        self.assertTrue(prompt.startswith(
            "The ultimate goal is to reach y=9 by making forward progress. You are at y=0."
        ))
        self.assertIn("Choose U, D, or S", prompt)
        self.assertIn("The game waits for this decision", prompt)
        self.assertIn("Put that reasoning in the thinking trace.", prompt)
        self.assertIn("The final answer must be exactly one letter: U, D, or S.", prompt)
        self.assertNotIn("context_mode", prompt)
        self.assertNotIn("Write reasoning only", prompt)
        self.assertNotIn("do not choose an action letter", prompt)
        self.assertNotIn("tokens in total", prompt)
        self.assertLess(prompt.index(SAMPLE_CONTEXT), prompt.index("The game waits"))

    def test_guidance_describes_one_response_revealed_in_chunks(self):
        prompt = build_reasoning_actor_prompt(
            SAMPLE_CONTEXT, current_y=0, token_guidance=32, response_tokens=256,
        )
        self.assertIn(SAMPLE_CONTEXT, prompt)
        self.assertIn("The token budget is 256 tokens, including reasoning.", prompt)
        self.assertIn(
            "This response is written once and revealed 32 tokens at a time.",
            prompt,
        )
        self.assertIn("another response is not written after every state change", prompt)
        self.assertIn("Put that reasoning in the thinking trace.", prompt)
        self.assertNotIn("Reason until the next move is clear", prompt)
        self.assertNotIn("The game waits for this decision", prompt)
        self.assertLess(prompt.index(SAMPLE_CONTEXT), prompt.index("revealed 32 tokens"))

    def test_thinking_off_asks_for_the_letter_only(self):
        prompt = build_reasoning_actor_prompt(SAMPLE_CONTEXT, current_y=0, thinking=False)
        self.assertIn(SAMPLE_CONTEXT, prompt)
        self.assertIn("The game waits for this decision.", prompt)
        self.assertIn("Reply with exactly one letter: U, D, or S.", prompt)
        self.assertIn("Do not explain the choice.", prompt)
        self.assertIn(
            "If the context contains Revealed reasoning, that text is the only reasoning for this move.",
            prompt,
        )
        self.assertNotIn("thinking trace", prompt)
        self.assertNotIn("Reason until the next move is clear", prompt)

    def test_prompt_restates_the_live_row(self):
        instructions = build_reasoning_actor_prompt("lane 1 is empty", current_y=4)
        self.assertIn(
            "The ultimate goal is to reach y=9 by making forward progress. You are at y=4.",
            instructions,
        )


class ReasoningActorActTests(unittest.TestCase):
    def test_act_does_not_take_context_mode(self):
        self.assertEqual(
            list(inspect.signature(ReasoningActorAgent.act).parameters),
            ["self", "context", "current_y", "goal_y"],
        )
        self.assertNotIn(
            "context_mode",
            inspect.signature(ReasoningActorAgent.__init__).parameters,
        )

    def test_default_budget_is_the_unbounded_ceiling(self):
        actor = _actor(lambda endpoint, payload: _chat("S"))
        self.assertEqual(actor.max_tokens, REASONING_ACTOR_MAX_TOKENS)
        self.assertTrue(actor.thinking)

    def test_act_calls_qwen_chat_and_returns_the_letter(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["endpoint"] = endpoint
            captured["payload"] = payload
            return _chat("U", thinking="lane above is open", eval_count=30)

        actor = _actor(fake_post)
        action = actor.act(SAMPLE_CONTEXT, current_y=0)
        payload = captured["payload"]
        self.assertEqual(action, "U")
        self.assertEqual(actor.last_action_source, "actor")
        self.assertEqual(captured["endpoint"], "chat")
        self.assertEqual(payload["model"], "qwen3:8b")
        self.assertTrue(payload["think"])
        self.assertEqual(payload["options"]["num_predict"], REASONING_ACTOR_MAX_TOKENS)
        self.assertIn(SAMPLE_CONTEXT, payload["messages"][0]["content"])
        self.assertIn("The game waits for this decision", payload["messages"][0]["content"])
        self.assertNotIn("tokens in total", payload["messages"][0]["content"])
        self.assertIsInstance(actor.last_result, GenerationResult)
        self.assertEqual(actor.last_result.content, "U")
        self.assertEqual(actor.last_result.thinking, "lane above is open")
        self.assertTrue(actor.last_result.think)
        self.assertIsNone(actor.last_result.error)

    def test_think_writes_one_trace_and_names_the_chunk_size(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["payload"] = payload
            return _chat("U", thinking="lane above stays open after the cars move", eval_count=40)

        actor = _actor(fake_post, max_tokens=256, token_guidance=32)
        observation = {"state": {"player_states": 0}, "state_string": "BOARD"}
        trace = actor.think(observation)
        content = captured["payload"]["messages"][0]["content"]
        self.assertIn("lane above stays open after the cars move", trace)
        self.assertIn("The token budget is 256 tokens, including reasoning.", content)
        self.assertIn("revealed 32 tokens at a time", content)
        self.assertIn("BOARD", content)
        self.assertEqual(captured["payload"]["options"]["num_predict"], 256)
        self.assertTrue(captured["payload"]["think"])
        self.assertEqual(actor.token_guidance, 32)

    def test_prose_is_a_failure_plus_fallback_s_without_a_second_call(self):
        calls = []

        def fake_post(endpoint, payload):
            calls.append(payload)
            return _chat("Choose U", thinking="up")

        actor = _actor(fake_post)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")
        self.assertEqual(len(calls), 1)
        self.assertEqual(actor.last_result.content, "Choose U")

    def test_truncated_letter_is_a_failure_plus_fallback_s(self):
        def fake_post(endpoint, payload):
            return _chat("U", done_reason="length")

        actor = _actor(fake_post)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")

    def test_empty_content_after_thinking_asks_once_for_the_letter(self):
        calls = []

        def fake_post(endpoint, payload):
            calls.append(payload)
            if len(calls) == 1:
                return _chat("", thinking="the lane above clears next", done_reason="length", eval_count=8192)
            return _chat("D", eval_count=1)

        actor = _actor(fake_post, max_tokens=8192)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), "D")
        self.assertEqual(actor.last_action_source, "actor")
        self.assertEqual([payload["think"] for payload in calls], [True, False])
        self.assertEqual(calls[1]["options"]["num_predict"], ANSWER_MAX_TOKENS)
        self.assertIn("Reply with only U, D, or S.", calls[1]["messages"][0]["content"])
        self.assertEqual(actor.last_result.thinking, "the lane above clears next")
        self.assertEqual(actor.last_result.content, "D")
        self.assertEqual(actor.last_result.output_tokens, 8193)
        self.assertEqual(actor.last_result.done_reason, "stop")

    def test_empty_follow_up_still_falls_back_to_s(self):
        calls = []

        def fake_post(endpoint, payload):
            calls.append(payload["think"])
            if len(calls) == 1:
                return _chat("", thinking="cut off", done_reason="length")
            return _chat("", done_reason="stop")

        actor = _actor(fake_post, max_tokens=32)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")
        self.assertEqual(calls, [True, False])
        self.assertEqual(actor.last_result.thinking, "cut off")

    def test_thinking_off_does_not_retry_an_empty_answer(self):
        calls = []

        def fake_post(endpoint, payload):
            calls.append(payload["think"])
            return _chat("", done_reason="stop")

        actor = _actor(fake_post, thinking=False, max_tokens=DIRECT_ACTOR_MAX_TOKENS)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(calls, [False])
        prompt = actor.last_result.prompt
        self.assertIn("Reply with exactly one letter: U, D, or S.", prompt)
        self.assertIn(
            "If the context contains Revealed reasoning, that text is the only reasoning for this move.",
            prompt,
        )
        self.assertNotIn("thinking trace", prompt)
        self.assertEqual(actor.last_result.max_tokens, DIRECT_ACTOR_MAX_TOKENS)
        self.assertFalse(actor.last_result.think)

    def test_failed_request_is_kept_and_not_retried(self):
        calls = []

        def boom(endpoint, payload):
            calls.append(endpoint)
            raise TimeoutError("slow")

        actor = _actor(boom)
        self.assertEqual(actor.act(SAMPLE_CONTEXT, current_y=0), FALLBACK_ACTION)
        self.assertEqual(actor.last_action_source, "fallback")
        self.assertEqual(calls, ["chat"])
        self.assertEqual(actor.last_result.content, "")
        self.assertIsNone(actor.last_result.response)
        self.assertIn("TimeoutError", actor.last_result.error)

    def test_invalid_fallback_and_budget_are_rejected(self):
        client = ModelClient(ModelConfig(), post_json_fn=lambda endpoint, payload: _chat("S"))
        with self.assertRaises(ValueError):
            ReasoningActorAgent(client, fallback_action="X")
        with self.assertRaises(ValueError):
            ReasoningActorAgent(client, max_tokens=0)
        with self.assertRaises(ValueError):
            ReasoningActorAgent(client, token_guidance=0)
        with self.assertRaises(ValueError):
            ReasoningActorAgent(client, thinking=False, token_guidance=8)
        with self.assertRaises(ValueError):
            build_reasoning_actor_prompt(SAMPLE_CONTEXT, current_y=0, token_guidance=0)
        with self.assertRaises(ValueError):
            build_reasoning_actor_prompt(
                SAMPLE_CONTEXT, current_y=0, thinking=False, token_guidance=8,
            )
        with self.assertRaises(ValueError):
            build_reasoning_actor_prompt(
                SAMPLE_CONTEXT, current_y=0, token_guidance=64, response_tokens=32,
            )
        with self.assertRaises(RuntimeError):
            ReasoningActorAgent(
                client, max_tokens=32,
            ).think({"state": {"player_states": 0}})


if __name__ == "__main__":
    unittest.main()

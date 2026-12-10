# Validate decision_model_experiments/models.py.
# Fake JSON transports exercise request paths, frozen sampling fields, parsed replies,
#   and preserved transport errors.
# Run: python -m unittest discover -s tests -p test_decision_models.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59

# Offline checks for the shared model client.
# They do not call Ollama and cannot be mistaken for episode performance.
import json
import unittest
from unittest import mock

from decision_model_experiments.models import (
    DEFAULT_REASONING_MODEL,
    ModelClient,
    ModelConfig,
    choice_probabilities,
    parse_action,
)


def _client(config=None, post_json_fn=None):
    return ModelClient(config or ModelConfig(), post_json_fn=post_json_fn)


class ParseActionTests(unittest.TestCase):
    def test_only_complete_single_actions_are_accepted(self):
        # Copied from test_model_freeway.py so the shared parser stays strict.
        for text, reason, expected in [
            ("U", "stop", "U"), (" d\n", "stop", "D"), ("S", "stop", "S"),
            ("Choose U", "stop", None), ("U S", "stop", None),
            ("U", "length", None), ("", "stop", None),
        ]:
            with self.subTest(text=text, reason=reason):
                response = {"message": {"content": text, "thinking": "U"},
                            "done_reason": reason}
                self.assertEqual(parse_action(response), expected)
        self.assertIsNone(parse_action(None, "HTTP failed"))

    def test_choice_probabilities_keep_u_d_and_s(self):
        response = {
            "answers": {
                "action": {
                    "type": "choice",
                    "choice": "U",
                    "probabilities": {"U": 0.4028833245836498, "d": 0.271, "S": "0.326"},
                },
            },
        }
        self.assertEqual(
            choice_probabilities(response),
            {"U": 0.4028833245836498, "D": 0.271, "S": 0.326},
        )
        self.assertIsNone(choice_probabilities({"answers": {"action": {"choice": "U"}}}))
        self.assertIsNone(choice_probabilities(None))


class ReasoningModelTests(unittest.TestCase):
    def test_default_model_is_qwen_reasoning(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["payload"] = payload
            return {"message": {"content": "S"}, "done_reason": "stop"}

        _client(post_json_fn=fake_post).call_reasoning_model(
            "Return only S.", max_tokens=8,
        )
        self.assertEqual(captured["payload"]["model"], DEFAULT_REASONING_MODEL)
        self.assertEqual(DEFAULT_REASONING_MODEL, "qwen3:8b")

    def test_payload_copies_frozen_sampling_fields(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["payload"] = payload
            return {"message": {"content": "S"}, "done_reason": "stop"}

        _client(
            ModelConfig(seed=7, temperature=0.6, num_ctx=4096),
            post_json_fn=fake_post,
        ).call_reasoning_model("Return only S.", max_tokens=8, think=True)
        payload = captured["payload"]
        self.assertEqual(payload["think"], True)
        self.assertEqual(payload["stream"], False)
        self.assertEqual(payload["options"]["seed"], 7)
        self.assertEqual(payload["options"]["temperature"], 0.6)
        self.assertEqual(payload["options"]["num_predict"], 8)
        self.assertEqual(payload["options"]["num_ctx"], 4096)

    def test_call_records_failed_requests(self):
        def boom(endpoint, payload):
            raise TimeoutError("slow")

        result = _client(post_json_fn=boom).call_reasoning_model(
            "Return only U.", max_tokens=4,
        )
        self.assertIsNone(result.response)
        self.assertEqual(result.content, "")
        self.assertIn("TimeoutError", result.error)

    def test_invalid_http_json_preserves_failure_without_action_or_usage(self):
        with mock.patch("decision_model_experiments.models.urlopen") as open_url:
            open_url.return_value.__enter__.return_value.read.return_value = b"<html>proxy error</html>"
            client = ModelClient(ModelConfig(host="http://example.invalid", timeout_seconds=12))
            result = client.call_reasoning_model("Return U.", max_tokens=4)

        open_url.assert_called_once()
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "http://example.invalid/api/chat")
        self.assertEqual(open_url.call_args.kwargs, {"timeout": 12})
        self.assertIsNone(result.response)
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)
        self.assertIn("JSONDecodeError", result.error)
        self.assertIsNone(parse_action(result.response, result.error))

    def test_call_extracts_chat_fields(self):
        def fake_post(endpoint, payload):
            self.assertEqual(endpoint, "chat")
            self.assertEqual(payload["model"], DEFAULT_REASONING_MODEL)
            return {
                "message": {"content": "U", "thinking": ""},
                "done_reason": "stop",
                "eval_count": 1,
                "prompt_eval_count": 6,
            }

        result = _client(post_json_fn=fake_post).call_reasoning_model(
            "Return only U.", max_tokens=4,
        )
        self.assertEqual(result.content, "U")
        self.assertIsNone(result.error)
        self.assertEqual(result.output_tokens, 1)
        self.assertEqual(parse_action(result.response, result.error), "U")


class InstantModelTests(unittest.TestCase):
    def test_default_model_is_the_same_frozen_qwen(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["payload"] = payload
            return {"message": {"content": "S"}, "done_reason": "stop"}

        _client(post_json_fn=fake_post).call_instant_model(
            "Return only S.", max_tokens=8,
        )
        self.assertEqual(captured["payload"]["model"], DEFAULT_REASONING_MODEL)
        self.assertEqual(captured["payload"]["think"], False)
        self.assertEqual(DEFAULT_REASONING_MODEL, "qwen3:8b")

    def test_payload_copies_frozen_sampling_fields(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["payload"] = payload
            return {"message": {"content": "U"}, "done_reason": "stop"}

        _client(
            ModelConfig(seed=7, temperature=0.6, num_ctx=4096),
            post_json_fn=fake_post,
        ).call_instant_model("Return only U.", max_tokens=4)
        payload = captured["payload"]
        self.assertEqual(payload["think"], False)
        self.assertEqual(payload["stream"], False)
        self.assertEqual(payload["options"]["seed"], 7)
        self.assertEqual(payload["options"]["temperature"], 0.6)
        self.assertEqual(payload["options"]["num_predict"], 4)
        self.assertEqual(payload["options"]["num_ctx"], 4096)

    def test_call_records_failed_requests(self):
        def boom(endpoint, payload):
            raise TimeoutError("slow")

        result = _client(post_json_fn=boom).call_instant_model(
            "Return only U.", max_tokens=4,
        )
        self.assertIsNone(result.response)
        self.assertEqual(result.content, "")
        self.assertIn("TimeoutError", result.error)
        self.assertIsNone(parse_action(result.response, result.error))

    def test_call_extracts_chat_fields(self):
        def fake_post(endpoint, payload):
            self.assertEqual(endpoint, "chat")
            self.assertEqual(payload["model"], DEFAULT_REASONING_MODEL)
            self.assertEqual(payload["think"], False)
            return {
                "message": {"content": "U", "thinking": ""},
                "done_reason": "stop",
                "eval_count": 1,
                "prompt_eval_count": 6,
            }

        result = _client(post_json_fn=fake_post).call_instant_model(
            "Return only U.", max_tokens=4,
        )
        self.assertEqual(result.content, "U")
        self.assertFalse(result.think)
        self.assertIsNone(result.error)
        self.assertEqual(result.output_tokens, 1)
        self.assertEqual(parse_action(result.response, result.error), "U")


class DecisionModelTests(unittest.TestCase):
    def test_choice_request_uses_systemone_and_freeway_actions(self):
        captured = {}

        def fake_post(endpoint, payload):
            captured["endpoint"] = endpoint
            captured["payload"] = payload
            return {
                "model": "d1",
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "D",
                        "probabilities": {"U": 0.2, "D": 0.7, "S": 0.1},
                        "confidence": 0.4,
                    },
                },
                "usage": {"input_tokens": 9, "output_tokens": 0},
            }

        result = _client(post_json_fn=fake_post).call_decision_model(
            "player y is 3", ["U", "D", "S"],
        )
        payload = captured["payload"]
        self.assertEqual(captured["endpoint"], "systemone")
        self.assertEqual(payload["model"], "d1")
        self.assertEqual(payload["state"], "player y is 3")
        self.assertEqual(
            payload["questions"]["action"]["criteria"],
            {"U": "Move up", "D": "Move down", "S": "Stay"},
        )
        self.assertNotIn("think", payload)
        self.assertNotIn("options", payload)
        self.assertEqual(result.content, "D")
        self.assertFalse(result.think)
        self.assertEqual(result.max_tokens, 0)
        self.assertEqual(result.input_tokens, 9)
        self.assertEqual(result.output_tokens, 0)
        self.assertIsNone(result.error)
        self.assertEqual(parse_action(result.response, result.error), "D")

    def test_posts_to_the_v1_systemone_path(self):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "model": "d1",
                    "answers": {
                        "action": {
                            "type": "choice",
                            "choice": "S",
                            "probabilities": {"U": 0.1, "D": 0.1, "S": 0.8},
                            "confidence": 0.6,
                        },
                    },
                    "usage": {"input_tokens": 3, "output_tokens": 0},
                }).encode("utf-8")

        def fake_urlopen(request, timeout=None):
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

        with mock.patch(
            "decision_model_experiments.models.urlopen", fake_urlopen,
        ):
            result = ModelClient().call_decision_model("Warmup.", ("U", "D", "S"))
        self.assertEqual(captured["url"], "http://localhost:11434/v1/systemone")
        self.assertEqual(set(captured["body"]["questions"]["action"]["criteria"]), {"U", "D", "S"})
        self.assertEqual(result.content, "S")
        self.assertEqual(parse_action(result.response, result.error), "S")

    def test_invalid_choice_is_not_an_action(self):
        def fake_post(endpoint, payload):
            return {
                "answers": {
                    "action": {"type": "choice", "choice": "up", "probabilities": {}, "confidence": 0},
                },
                "usage": {"input_tokens": 1, "output_tokens": 0},
            }

        result = _client(post_json_fn=fake_post).call_decision_model(
            "state", {"U": "Up", "D": "Down", "S": "Stay"},
        )
        self.assertEqual(result.content, "up")
        self.assertIsNone(parse_action(result.response, result.error))

    def test_failed_request_is_kept(self):
        def boom(endpoint, payload):
            raise TimeoutError("slow")

        result = _client(post_json_fn=boom).call_decision_model(
            "state", ["U", "D", "S"],
        )
        self.assertIsNone(result.response)
        self.assertEqual(result.content, "")
        self.assertIn("TimeoutError", result.error)
        self.assertIsNone(parse_action(result.response, result.error))

    def test_fewer_than_two_categories_is_rejected(self):
        with self.assertRaises(ValueError):
            _client().call_decision_model("state", ["U"])


if __name__ == "__main__":
    unittest.main()

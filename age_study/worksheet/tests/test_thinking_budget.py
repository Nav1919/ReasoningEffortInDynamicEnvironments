# Check frozen request bytes, generation caps, forced continuation, retry accounting, and
# tokenizer preloading.
# Run python -m unittest discover -s age_study/worksheet/tests -p test_thinking_budget.py -v. Uses
# a saved request fixture, fake tokenizer, and canned replies.
# Covers age_study/collect_calls.py, age_study/worksheet/config.py, dtf/clients.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67.

"""Test thinking caps and parser retries offline. Run worksheet unittest discovery.
Inputs: canned chat/completion responses and a fake tokenizer. Output: test results.
"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from age_study import collect_calls as calls
from dtf.clients import PLAYER_MODES, QwenClient

CLEAN = """U -> lane 3: no cars => SAFE
S -> lane 2: no cars => SAFE
D -> lane 1: no cars => SAFE
Answer: U"""
TRACE = "Check the destination lane.\nThen project the next span. "
TEMPLATE = "template\n<assistant>\n<think>\n"


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert messages == [{"role": "user", "content": "BOARD"}]
        assert not tokenize and add_generation_prompt and enable_thinking
        return TEMPLATE

    def encode(self, text, *, add_special_tokens):
        return text.split()


def response(tokens, **choice):
    return ({"choices": [choice], "usage": {"completion_tokens": tokens, "prompt_tokens": 10}}, None, 0.1)


def chat(text, tokens, *, trace=None, finish="stop"):
    return response(tokens, message={"content": text, "reasoning_content": trace}, finish_reason=finish)


def payload_transcript(variant, mode, *, client=None, reading=False):
    """Capture outgoing wire bodies with canned responses covering each route."""
    if reading:
        replies = [chat("U", 1)]
    elif mode == "thinking_budget":
        replies = [chat("", 2000, trace=TRACE, finish="length"),
                   response(4, text="Incomplete worksheet"), chat(CLEAN, 30)]
    elif mode == "thinking_unbudgeted":
        replies = [chat("", 8192, trace=TRACE, finish="length"), chat(CLEAN, 30)]
    else:
        replies = [chat("Incomplete worksheet", 4), chat(CLEAN, 30)]
    if client is not None:
        with patch("dtf.clients.request_api", side_effect=[reply[0] for reply in replies]) as send:
            if reading:
                client.complete_reading("BOARD")
            else:
                client.complete_worksheet("BOARD", thinking=True)
            return [(call.args[3], json.dumps(call.args[2])) for call in send.call_args_list]

    with patch.object(calls, "post", side_effect=replies) as post, patch.object(calls, "_tokenizer", Tokenizer()):
        calls.run_worksheet_job(dict(prompt="BOARD", seed=7, variant=variant), {}, "fake/v1")
    return [(call.args[1], json.dumps(call.args[2])) for call in post.call_args_list]


class ThinkingBudgetTests(unittest.TestCase):
    def generate(self, variant, replies):
        with patch.object(calls, "post", side_effect=replies) as post, patch.object(calls, "_tokenizer", Tokenizer()):
            record = calls.run_worksheet_job(dict(prompt="BOARD", seed=7, variant=variant), {}, "fake/v1")
        return record, [call.args[1:] for call in post.call_args_list]

    def test_existing_worksheet_and_dtf_payloads_match_head_bytes(self):
        # Captured at fa77d6c2888154873906a8b0e9302237358ac153. Keep the wire
        # strings as captured so key order and whitespace are checked too.
        fixture = Path(__file__).with_name("head_request_payloads.json")
        expected = json.loads(fixture.read_text())

        def assert_wire_bytes(transcript, mode):
            self.assertEqual(
                [(route, body.encode("utf-8")) for route, body in transcript],
                [(route, body.encode("utf-8")) for route, body in expected[mode]],
            )

        for variant in (*calls.WORKSHEET_VARIANTS, *calls.LEGACY_WORKSHEET_VARIANTS):
            with self.subTest(worksheet=variant):
                mode = calls.LEGACY_WORKSHEET_VARIANTS.get(variant, variant).removesuffix("_examples")
                assert_wire_bytes(payload_transcript(variant, mode), mode)
        for variant in PLAYER_MODES:
            with self.subTest(dtf=variant):
                client = QwenClient("fake/v1", variant=variant, tok=Tokenizer())
                assert_wire_bytes(payload_transcript(variant, variant, client=client), f"dtf_{variant}")
                assert_wire_bytes(payload_transcript(variant, variant, client=client, reading=True), "reading")

    def test_budget_cut_keeps_exact_reasoning_and_does_not_duplicate_opener(self):
        for message in (chat("", calls.THINKING_BUDGET, trace=TRACE, finish="length"),
                        chat("<think>\n" + TRACE, calls.THINKING_BUDGET, finish="length")):
            with self.subTest(message=message):
                record, requests = self.generate("thinking_budget", [message, response(42, text=CLEAN)])
                self.assertEqual([route for route, _ in requests], ["/chat/completions", "/completions"])
                self.assertEqual(requests[0][1]["max_tokens"], calls.THINKING_BUDGET)
                self.assertEqual(requests[1][1]["max_tokens"], calls.WORKSHEET_MAX_TOKENS)
                self.assertEqual(requests[1][1]["prompt"], TEMPLATE + TRACE + calls.FORCE_WORKSHEET)
                self.assertTrue(record["cap_hit"])
                self.assertTrue(record["format_ok"])
                self.assertEqual(record["content"], CLEAN)
                self.assertEqual(record["thinking_tokens"], calls.THINKING_BUDGET)
                self.assertEqual(record["worksheet_tokens"], 42)
                self.assertEqual(record["total_tokens"], calls.THINKING_BUDGET + 42)
                self.assertFalse(record["retried"])

    def test_budget_finished_reply_needs_no_completion(self):
        record, requests = self.generate("thinking_budget", [chat(CLEAN, 80, trace=TRACE)])
        self.assertEqual(len(requests), 1)
        self.assertFalse(record["cap_hit"])
        self.assertTrue(record["format_ok"])

    def test_one_parser_retry_and_cost_in_each_mode(self):
        missing = CLEAN.rsplit("\n", 1)[0]
        for variant in ("worksheet", *calls.THINKING_VARIANTS):
            with self.subTest(variant=variant):
                record, requests = self.generate(variant, [chat(missing, 20), chat(CLEAN, 35)])
                self.assertEqual(len(requests), 2)
                self.assertFalse(requests[1][1]["chat_template_kwargs"]["enable_thinking"])
                retry = requests[1][1]["messages"][0]["content"]
                self.assertIn("Your answer was missing the Answer line.", retry)
                self.assertIn("Expected exactly U, S, D, Answer in that order.", retry)
                self.assertTrue(record["retried"])
                self.assertTrue(record["format_ok"])
                self.assertEqual(record["total_tokens"], 55)

    def test_budget_charges_for_forced_completion_and_failed_retry(self):
        record, requests = self.generate("thinking_budget", [
            chat("", calls.THINKING_BUDGET, trace=TRACE, finish="length"),
            response(15, text="Missing lines"), chat("Still malformed.", 9),
        ])
        self.assertEqual(len(requests), 3)
        self.assertEqual(record["total_tokens"], calls.THINKING_BUDGET + 24)
        self.assertEqual(record["worksheet_tokens"], 24)
        self.assertTrue(record["retried"])
        self.assertFalse(record["format_ok"])
        self.assertEqual(record["category"], "malformed")

    def test_unbudgeted_missing_final_answer_has_one_thinking_off_followup(self):
        record, requests = self.generate("thinking_unbudgeted", [
            chat("", 8192, trace=TRACE, finish="length"), chat(CLEAN, 35),
        ])
        self.assertTrue(record["answer_followup"])
        self.assertEqual([payload["max_tokens"] for _, payload in requests], [8192, 512])
        self.assertEqual(record["total_tokens"], 8227)

    def test_tokenizer_preloads_before_worksheet_executor(self):
        argv = ["collect_calls", "worksheet", "--variant", "thinking_budget",
                "--split", "train", "--out", "/tmp/unused-dtf-preload.jsonl", "--limit", "1"]
        with patch("sys.argv", argv), patch.object(calls, "tokenizer") as tok, patch.object(calls, "execute") as run:
            run.side_effect = lambda *_: tok.assert_called_once_with()
            calls.main()
            run.assert_called_once()

# Exercise paired bootstrap estimates, provider fallback and usage, and dry-run
# cache accounting with synthetic scores and replies. No endpoint is contacted.
# Run: python -m unittest discover -s dtf/tests -p test_contracts.py -v

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

from age_study.collect_calls import worksheet_payload
from age_study.worksheet.config import THINKING_BUDGET
from dtf.bootstrap import paired_interval
from dtf.clients import QwenClient, READING_BUDGET, request_api
from dtf.dry_run import Estimate, WORKSHEET_ESTIMATE
from dtf.runtime import RunRuntime


def reading_reply(answer, completion_tokens=3, prompt_tokens=12):
    return json.dumps({
        "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens},
    }).encode()


class PairedIntervalTests(unittest.TestCase):
    def test_uniform_improvement_has_a_point_interval(self):
        interval = paired_interval({"a": 0.25, "b": 0.5}, {"b": 0.75, "a": 0.5})
        self.assertEqual(interval, {
            "lower": 0.25, "upper": 0.25, "level": 0.90,
            "resamples": 2000, "seed": 0, "paired_boards": 2,
        })

    def test_mixed_deltas_are_seeded_and_order_independent(self):
        before = {"a": 1, "b": 0, "c": 0}
        after = {"a": 0, "b": 1, "c": 1}
        interval = paired_interval(before, after)
        self.assertEqual(interval, paired_interval(dict(reversed(tuple(before.items()))),
                                                    dict(reversed(tuple(after.items())))))
        self.assertLess(interval["lower"], 0)
        self.assertGreater(interval["upper"], 0)
        self.assertEqual(interval["paired_boards"], 3)

    def test_empty_or_different_board_sets_have_no_interval(self):
        self.assertIsNone(paired_interval({}, {}))
        self.assertIsNone(paired_interval({"a": 0, "b": 1}, {"a": 1, "c": 0}))


class ClientContractTests(unittest.TestCase):
    def test_provider_endpoint_and_payload_preserve_request_values(self):
        payload = {"messages": [{"role": "user", "content": "Board"}], "seed": 7}
        with patch("dtf.clients.urlopen", return_value=io.BytesIO(b'{"id": "fixture"}')) as open_url:
            result = request_api("https://provider.invalid/v1/chat/completions/",
                                 "fixture-key", payload, "/completions")
        request, = open_url.call_args.args
        self.assertEqual(request.full_url, "https://provider.invalid/v1/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture-key")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(request.data), payload)
        self.assertEqual(open_url.call_args.kwargs["timeout"], 1800)
        self.assertEqual(result, {"id": "fixture"})

    def test_provider_failures_return_empty_replies_and_record_attempts(self):
        client = QwenClient("https://provider.invalid/v1", variant="worksheet")
        failures = (URLError("unavailable"), TimeoutError("deadline"), io.BytesIO(b"<not JSON>"))
        with patch("dtf.clients.urlopen", side_effect=failures):
            for expected in ("unavailable", "deadline", "Expecting value"):
                with self.subTest(expected=expected):
                    reply = client.complete_reading("Board")
                    self.assertEqual((reply.text, reply.tokens), ("", 0))
                    self.assertFalse(reply.metrics["cache_hit"])
                    self.assertEqual(reply.metrics["calls"], 1)
                    self.assertIn(expected, reply.metrics["error"])
        self.assertEqual((client.calls, client.completion_tokens, client.prompt_tokens), (3, 0, 0))

    def test_failed_request_is_retried_and_a_cache_hit_keeps_logical_tokens(self):
        with TemporaryDirectory() as folder:
            runtime = RunRuntime(folder, "reading")
            client = QwenClient("https://provider.invalid/v1", variant="worksheet", runtime=runtime)
            with patch("dtf.clients.urlopen", side_effect=(
                TimeoutError("first attempt"), io.BytesIO(reading_reply('{"answer": 2}'))
            )) as transport:
                failed = client.complete_reading("Board")
                fresh = client.complete_reading("Board")
                cached = client.complete_reading("Board")
            self.assertEqual(transport.call_count, 2)
            self.assertIn("first attempt", failed.metrics["error"])
            self.assertEqual((fresh.text, fresh.tokens), ('{"answer": 2}', 3))
            self.assertEqual((cached.text, cached.tokens), (fresh.text, fresh.tokens))
            self.assertEqual((cached.metrics["calls"], cached.metrics["uncached_tokens"]), (0, 0))
            self.assertTrue(cached.metrics["cache_hit"])
            self.assertEqual((client.calls, client.completion_tokens, client.prompt_tokens), (2, 3, 12))
            self.assertEqual(runtime.health.state["errors"], 1)
            self.assertEqual(runtime.health.state["calls_done"], 2)


class DryRunAccountingTests(unittest.TestCase):
    def test_counts_only_missing_requests_and_missing_budget_completions(self):
        with TemporaryDirectory() as folder:
            cache = RunRuntime(folder).cache
            route = "/chat/completions"
            variant = "thinking_budget"
            stopped = {"choices": [{"message": {"content": "finished"}, "finish_reason": "stop"}]}
            capped = {"choices": [{"message": {"content": "", "reasoning_content": "cut"},
                                   "finish_reason": "length"}],
                      "usage": {"completion_tokens": THINKING_BUDGET}}
            cache.remember(route, worksheet_payload("finished", variant, 7), lambda: stopped)
            cache.remember(route, worksheet_payload("needs close", variant, 7), lambda: capped)
            closed = worksheet_payload("already closed", variant, 7)
            cache.remember(route, closed, lambda: capped)
            cache.remember("worksheet-forced-v1", closed, lambda: True)
            recent = [{"mode": "fast", "completion_tokens": 3},
                      {"mode": "deliberate", "completion_tokens": 50}]
            with patch("dtf.dry_run.load_jsonl", return_value=recent):
                estimate = Estimate(folder)
            for prompt in ("finished", "already closed", "needs close", "needs close"):
                estimate.request(prompt, variant)
            self.assertEqual(estimate.totals(), (1, WORKSHEET_ESTIMATE))
            estimate.request("new reading", "reading")
            estimate.request("missing chat and close", variant)
            self.assertEqual(estimate.totals(), (4, READING_BUDGET + THINKING_BUDGET + 2 * WORKSHEET_ESTIMATE))

    def test_read_only_estimate_leaves_missing_cache_uncreated(self):
        with TemporaryDirectory() as folder:
            uncreated = Path(folder) / "uncreated"
            recent = [{"mode": "fast", "completion_tokens": 3},
                      {"mode": "deliberate", "completion_tokens": 50}]
            with patch("dtf.dry_run.load_jsonl", return_value=recent):
                estimate = Estimate(uncreated)
            estimate.request("a worksheet", "thinking_unbudgeted")
            self.assertEqual(estimate.totals(), (1, 50))
            self.assertFalse(uncreated.exists())

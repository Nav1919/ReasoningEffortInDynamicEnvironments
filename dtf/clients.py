# Adapts the study's OpenAI-compatible service to the probe interface.
# Probe replies retain visible text, generated tokens, and available usage metrics.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Tests: dtf/tests/test_runtime.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Added regression coverage: dtf/tests/test_contracts.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/74).
# Remaining coverage: Live provider integration remains unverified.

"""Model client contract and OpenAI-compatible transport. Import QwenClient or Reply.
Inputs: model prompts, player mode and optional run cache. Outputs: visible text and usage.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from urllib.error import URLError
from urllib.request import Request, urlopen

from age_study.collect_calls import MODEL, generate_variant, split_reply, tokenizer, worksheet_payload
from age_study.worksheet.config import THINKING_VARIANTS

PLAYER_MODES = (*THINKING_VARIANTS, "worksheet")
DEFAULT_PLAYER = "thinking_budget"
READING_BUDGET = 16


@dataclass(frozen=True)
class Reply:
    text: str
    tokens: int
    metrics: dict | None = None


def reading_payload(prompt, seed=7):
    return dict(worksheet_payload(prompt, "worksheet", seed), max_tokens=READING_BUDGET)


def request_api(url, key, payload, route):
    base = url.rstrip("/").removesuffix("/chat/completions")
    request = Request(base + route, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urlopen(request, timeout=1800) as response:
        return json.load(response)


def request_chat(url, key, payload):
    return request_api(url, key, payload, "/chat/completions")


class QwenClient:
    def __init__(self, url, key="EMPTY", seed=7, variant=DEFAULT_PLAYER, tok=None, runtime=None, workers=1):
        if variant not in PLAYER_MODES:
            raise ValueError(f"Unknown player mode: {variant}")
        self.url, self.key, self.seed, self.variant = url, key, seed, variant
        self.tok = tokenizer() if tok is None and variant in THINKING_VARIANTS else tok
        self.runtime, self.workers = runtime, workers
        self.lock = Lock()
        self.calls = self.completion_tokens = self.prompt_tokens = 0

    def parallel(self, function, jobs):
        if self.workers == 1:
            yield from map(function, jobs)
        else:
            with ThreadPoolExecutor(self.workers) as pool:
                yield from pool.map(function, jobs)

    def _send(self, route, payload):
        start = monotonic()
        try:
            response = request_api(self.url, self.key, payload, route)
            return response, None, monotonic() - start
        except (URLError, TimeoutError, ValueError) as exc:
            return None, str(exc), monotonic() - start

    def _record_usage(self, calls, tokens, prompts):
        with self.lock:
            self.calls += calls
            self.completion_tokens += tokens
            self.prompt_tokens += prompts or 0

    def complete_reading(self, prompt):
        payload = reading_payload(prompt, self.seed)
        if self.runtime:
            result, error, _, hit = self.runtime.send("/chat/completions", payload, "reading", self._send)
        else:
            result, error, _ = self._send("/chat/completions", payload)
            hit = False
        choice = ((result or {}).get("choices") or [{}])[0]
        _, content = split_reply(choice.get("message") or {})
        usage = (result or {}).get("usage") or {}
        tokens = usage.get("completion_tokens", 0)
        self._record_usage(int(not hit), 0 if hit else tokens, 0 if hit else usage.get("prompt_tokens"))
        return Reply(content, tokens, dict(calls=int(not hit), uncached_tokens=0 if hit else tokens, cache_hit=hit, error=error))

    def complete(self, prompt, *, thinking):
        return self.complete_reading(prompt)

    def complete_worksheet(self, prompt, *, thinking):
        variant = self.variant if thinking else "worksheet"
        if self.runtime:
            record = self.runtime.worksheet(prompt, variant, self.seed, self._send, self.tok)
        else:
            record = generate_variant(prompt, variant, self.seed, self._send, tok=self.tok)
        tokens = record["total_tokens"] or 0
        calls = record.get("uncached_calls", record["calls"])
        self._record_usage(calls, record.get("uncached_tokens", tokens), record["prompt_tokens"] if calls else 0)
        metrics = {key: record[key] for key in (
            "thinking_tokens", "worksheet_tokens", "total_tokens", "cap_hit", "retried",
            "format_ok", "category", "error",
        )}
        return Reply(record["content"], tokens, dict(metrics, calls=calls, uncached_tokens=record.get("uncached_tokens", tokens)))

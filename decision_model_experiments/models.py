# Adapt Ollama chat and System One responses to the decision agents’ shared result
#   contract.
# Import ModelClient and ModelConfig. The client accepts an optional fake JSON
#   transport. Transport errors and unusable replies are recorded alongside any token
#   and timing fields.
# Tests: tests/test_decision_models.py and the decision agent suites.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59
# Added regression coverage: tests/test_decision_models.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/76).

"""Call local LLMs.

- call_reasoning_model: Qwen via Ollama `/api/chat` (default `qwen3:8b`); thinking on by default
- call_instant_model: same Ollama chat path and frozen tag; thinking off by default
- call_decision_model: System One via Ollama `/v1/systemone` (default `d1`); one choice among the supplied categories

Tests: `python -m unittest tests.test_decision_models -v`
"""

import json
import time
from dataclasses import dataclass
from urllib.request import Request, urlopen


DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_REASONING_MODEL = "qwen3:8b"
DEFAULT_DECISION_MODEL = "d1"
DECISION_QUESTION = "action"
# Short labels for the Freeway letters. Unknown categories describe themselves.
FREEWAY_ACTION_CRITERIA = {
    "U": "Move up",
    "D": "Move down",
    "S": "Stay",
}


def _request_path(endpoint):
    # Chat and model metadata stay on `/api`. System One is `/v1/systemone`.
    if endpoint == "systemone":
        return "/v1/systemone"
    if endpoint.startswith("/"):
        return endpoint
    return f"/api/{endpoint}"


def post_json(endpoint, payload, host=DEFAULT_HOST, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    # Same local Ollama POST as run_model_freeway.py, with an explicit host so
    # tests can inject a fake transport without starting a server.
    request = Request(
        f"{host.rstrip('/')}{_request_path(endpoint)}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def choice_criteria(categories):
    """Map category labels to System One choice criteria.

    A dict is used as given. A sequence of labels uses the Freeway wording
    for U, D, and S, and the label itself for any other category.
    """
    if isinstance(categories, dict):
        items = list(categories.items())
    elif isinstance(categories, (list, tuple)):
        items = []
        for category in categories:
            key = str(category).strip()
            items.append((key, FREEWAY_ACTION_CRITERIA.get(key, key)))
    else:
        raise TypeError("categories must be a dict or a sequence of labels")
    criteria = {}
    for key, description in items:
        label = str(key).strip()
        if not label:
            raise ValueError("decision categories must be non-empty")
        if label in criteria:
            raise ValueError(f"duplicate decision category: {label}")
        criteria[label] = None if description is None else str(description)
    if len(criteria) < 2:
        raise ValueError("decision categories need at least two options")
    return criteria


def systemone_choice_payload(model, state, categories, keep_alive="5m"):
    """Build one `/v1/systemone` choice request. The state is judged, not chatted."""
    if not str(state or "").strip():
        raise ValueError("decision state must be non-empty")
    return {
        "model": model,
        "state": state,
        "keep_alive": keep_alive,
        "questions": {
            DECISION_QUESTION: {
                "type": "choice",
                "instructions": "Choose the next Freeway action.",
                "criteria": choice_criteria(categories),
            },
        },
    }


def _systemone_answer(response):
    # The named question is the Freeway action. Some replies omit that key
    # and put the only choice answer under another name.
    if not isinstance(response, dict):
        return None
    answers = response.get("answers")
    if not isinstance(answers, dict):
        return None
    answer = answers.get(DECISION_QUESTION)
    if isinstance(answer, dict):
        return answer
    for candidate in answers.values():
        if isinstance(candidate, dict) and candidate.get("type") == "choice":
            return candidate
    return None


def _systemone_choice(response):
    answer = _systemone_answer(response)
    if not isinstance(answer, dict):
        return None
    if answer.get("type") not in (None, "choice"):
        return None
    choice = answer.get("choice")
    if not isinstance(choice, str):
        return None
    return choice


def choice_probabilities(response):
    """Return U/D/S probabilities from a System One reply, or None if absent."""
    answer = _systemone_answer(response)
    if not isinstance(answer, dict):
        return None
    raw = answer.get("probabilities")
    if not isinstance(raw, dict) or not raw:
        return None
    probabilities = {}
    for key, value in raw.items():
        label = str(key).strip().upper()
        if label not in {"U", "D", "S"}:
            continue
        try:
            probabilities[label] = float(value)
        except (TypeError, ValueError):
            continue
    return probabilities or None


def parse_action(response, error=None):
    # Accept only one completed action, ignoring case and surrounding
    # whitespace. Never extract an action from prose, thinking, or a
    # probability that was not the selected choice.
    if error is not None or not isinstance(response, dict):
        return None
    if isinstance(response.get("message"), dict):
        content = response["message"].get("content", "")
        action = content.strip().upper()
        if response.get("done_reason") == "stop" and action in {"U", "D", "S"}:
            return action
        return None
    choice = _systemone_choice(response)
    if choice is None:
        return None
    action = choice.strip().upper()
    return action if action in {"U", "D", "S"} else None


@dataclass(frozen=True)
class ModelConfig:
    """Connection and sampling settings for local model calls."""

    reasoning_model: str = DEFAULT_REASONING_MODEL
    decision_model: str = DEFAULT_DECISION_MODEL
    seed: int = 0
    temperature: float = 0.6
    num_ctx: int = 4096
    host: str = DEFAULT_HOST
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    keep_alive: str = "5m"


@dataclass(frozen=True)
class GenerationResult:
    """One model call, including failed requests that must be logged."""

    prompt: str
    max_tokens: int
    think: bool
    payload: dict
    response: dict | None
    error: str | None
    content: str
    thinking: str
    done_reason: str | None
    output_tokens: int | None
    input_tokens: int | None
    latency_seconds: float


class ModelClient:
    def __init__(self, config=None, post_json_fn=None):
        self.config = config or ModelConfig()
        self._post_json = post_json_fn or self._post_to_configured_host

    def _post_to_configured_host(self, endpoint, payload):
        return post_json(
            endpoint,
            payload,
            host=self.config.host,
            timeout_seconds=self.config.timeout_seconds,
        )

    def _build_chat_payload(self, model, prompt, max_tokens, think):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive token count")
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "think": think,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": self.config.temperature,
                "seed": self.config.seed,
                "num_predict": max_tokens,
                "num_ctx": self.config.num_ctx,
            },
        }

    def _call_chat(self, model, prompt, max_tokens, think):
        # One Ollama /api/chat round-trip for both the reasoning and instant
        # models. Failures stay in GenerationResult so the runner can log them.
        payload = self._build_chat_payload(model, prompt, max_tokens, think)
        started = time.perf_counter()
        try:
            response = self._post_json("chat", payload)
            error = None
        except Exception as exception:
            response = None
            error = f"{type(exception).__name__}: {exception}"
        latency_seconds = time.perf_counter() - started
        message = (response or {}).get("message") or {}
        return GenerationResult(
            prompt=prompt,
            max_tokens=max_tokens,
            think=bool(think),
            payload=payload,
            response=response,
            error=error,
            content=message.get("content") or "",
            thinking=message.get("thinking") or "",
            done_reason=(response or {}).get("done_reason"),
            output_tokens=(response or {}).get("eval_count"),
            input_tokens=(response or {}).get("prompt_eval_count"),
            latency_seconds=latency_seconds,
        )

    def call_reasoning_model(self, prompt, max_tokens, think=True):
        return self._call_chat(
            self.config.reasoning_model, prompt, max_tokens, think,
        )

    def call_instant_model(self, prompt, max_tokens, think=False):
        # Same frozen Qwen tag as the observer. Thinking stays off unless a
        # later experiment explicitly asks the instant model to reason.
        return self._call_chat(
            self.config.reasoning_model, prompt, max_tokens, think,
        )

    def call_decision_model(self, prompt, categories):
        """Ask the System One model to choose one category for this state.

        `prompt` is the state being judged. `categories` is a sequence of
        labels, or a dict of label to description. Failures stay in
        GenerationResult so the runner can log them. This call does not
        generate text and does not send chat sampling options.
        """
        payload = systemone_choice_payload(
            self.config.decision_model,
            prompt,
            categories,
            keep_alive=self.config.keep_alive,
        )
        started = time.perf_counter()
        try:
            response = self._post_json("systemone", payload)
            error = None
            if isinstance(response, dict) and response.get("error") and "answers" not in response:
                error = str(response["error"])
        except Exception as exception:
            response = None
            error = f"{type(exception).__name__}: {exception}"
        latency_seconds = time.perf_counter() - started
        choice = _systemone_choice(response) if isinstance(response, dict) and error is None else None
        usage = (response or {}).get("usage") if isinstance(response, dict) else None
        usage = usage or {}
        return GenerationResult(
            prompt=prompt,
            max_tokens=0,
            think=False,
            payload=payload,
            response=response,
            error=error,
            content=choice or "",
            thinking="",
            done_reason="stop" if choice else None,
            output_tokens=usage.get("output_tokens"),
            input_tokens=usage.get("input_tokens"),
            latency_seconds=latency_seconds,
        )

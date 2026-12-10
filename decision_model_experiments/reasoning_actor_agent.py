# Run a Qwen actor directly, with thinking, or with guided trace reveal.
# Import ReasoningActorAgent and pass a ModelClient. Each mode has its own expected
#   action format and retry behavior. Raw attempts are retained for trace inspection.
# Tests: tests/test_reasoning_actor_agent.py and tests/test_experiment_runner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61

"""Choose a Freeway action with the Qwen reasoning model.

The reasoning actor plays alone. It receives the same context string as the
System One actor, thinks before it answers, and returns one move. The
discrete runner waits for that move, so traffic does not advance during
the call.

Hypothesis: with the board held still, the default reasoning model
(`qwen3:8b`) can select U, D, or S well enough to cross. This module does
not run that episode and does not record a result.

Import: `from decision_model_experiments.reasoning_actor_agent import ReasoningActorAgent`
Call: `ReasoningActorAgent(client).act(context, current_y) -> "U"|"D"|"S"`
`actor.last_result` is the full `GenerationResult` for tokens, latency, and failures.
`actor.last_action_source` is `"actor"` on a parsed letter, otherwise `"fallback"`.

The call uses `call_reasoning_model` (Ollama chat). Thinking is on by
default. `--thinking off` is the no-reasoning variation of the same
`qwen3:8b` actor. It does not write a thinking trace. It evaluates U,
D, and S on the current observation, in compact entries, and ends with
`ACTION: U`, `ACTION: D`, or `ACTION: S`. Bold markers around that line
are ignored. A reply that still does not parse is requested again, up
to 3 retries. Each call is kept on `actor.last_attempts` for the
episode log. After those retries, the move falls back to S. A failed
request is not retried. The letter-only thinking-off
call remains for a revealed-reasoning move (`--qwen-actor` and
`--guidance`), which must not add this evaluation.

`token_guidance` is optional and is only used by `think`. When the runner
is started with `--reasoning --guidance`, it passes `--time-pressure`
here. `think` writes one response, including reasoning, under the
generation ceiling. The runner then reveals that response
`--time-pressure` tokens at a time and does not ask for another response
until those chunks are used. The per-step letter is a separate
thinking-off `act` call. The chunk size is an instruction in the prompt,
not a second generation after every state change.

Ceilings, applied by the runner only for `--reasoning` and written into
that episode log:
- `REASONING_ACTOR_MAX_TOKENS` (8192) is the generation ceiling when
  thinking is on. The model may stop earlier. Override with
  `--reasoning-tokens`.
- `EVALUATION_ACTOR_MAX_TOKENS` (256) is the ceiling for
  `--reasoning --thinking off`. The reply is one compact entry per
  legal action, then the ACTION line. The model may stop earlier.
- `DIRECT_ACTOR_MAX_TOKENS` (16) is the letter-only ceiling. It is used
  when a revealed trace already supplies the reasoning.
- `REASONING_ACTOR_NUM_CTX` (16384) is the context window for this agent.
- `REASONING_ACTOR_TIMEOUT_SECONDS` (1800) is the wait for one decision.
If thinking uses the whole generation ceiling and the final answer is
empty, one follow-up call with thinking off asks for the letter. That
follow-up is still the same observation. A run that started with thinking
off does not make that second call.

Run from the repository root, with Ollama serving `qwen3:8b`:

    python -m decision_model_experiments.experiment_runner \\
        --reasoning --seed 0 --no-render \\
        --log-path logs/reasoning_actor_seed0.json
    python -m decision_model_experiments.experiment_runner \\
        --reasoning --thinking off --seed 0 --no-render \\
        --log-path logs/qwen8b_direct_seed0.json

Tests: `python -m unittest tests.test_reasoning_actor_agent -v`
They stub the client and do not call Ollama.
"""

import copy
import json
import re

from decision_model_experiments.actor_agent import (
    FALLBACK_ACTION,
    FREEWAY_GOAL_Y,
    build_actor_prompt,
)
from decision_model_experiments.models import GenerationResult, parse_action
from decision_model_experiments.observer_agent import convert_scalar, reasoning_trace


# A ceiling, not a reveal budget. The model may stop as soon as the letter
# is ready. 8192 leaves room for a full think-then-letter reply.
REASONING_ACTOR_MAX_TOKENS = 8192
# Prompt plus that reply. This window is used only by the reasoning actor.
REASONING_ACTOR_NUM_CTX = 16384
# One decision. A local 14B think can outlast the shared 180s client timeout.
REASONING_ACTOR_TIMEOUT_SECONDS = 1800
# The follow-up asks for a single letter, so it does not get the thinking budget.
# A thinking-off run uses the same size: the whole reply is that letter.
ANSWER_MAX_TOKENS = 16
DIRECT_ACTOR_MAX_TOKENS = ANSWER_MAX_TOKENS
# Three short entries plus the ACTION line. This is generated content,
# not a hidden thinking trace, so it is larger than the one-letter ceiling
# and much smaller than a reasoning reply.
EVALUATION_ACTOR_MAX_TOKENS = 256
# The first reply counts as the decision. These are the extra calls made
# when that reply has no usable ACTION line.
EVALUATION_PARSE_RETRIES = 3
_ACTION_LINE = re.compile(r"ACTION:\s*([UDS])\s*", re.IGNORECASE)
# Qwen often wraps the choice as **ACTION: U**. The marks are emphasis,
# not part of the choice. One pair, of either bold or italic markers.
_EMPHASIS_LINE = re.compile(
    r"^(?P<mark>\*\*|__|\*)\s*(?P<body>.*?)\s*(?P=mark)$"
)


def _validated_token_guidance(token_guidance, thinking):
    """Return the instructed length, or None when guidance is off.

    The count includes the thinking trace, so a letter-only call cannot
    carry it. Zero and negative lengths are not a budget.
    """
    if token_guidance is None:
        return None
    count = int(token_guidance)
    if count <= 0:
        raise ValueError("token_guidance must be a positive token count")
    if not thinking:
        raise ValueError(
            "token_guidance requires thinking, because the count includes reasoning"
        )
    return count


def _live_context(observation, board="full"):
    """The same live-state context the runner gives an unguided reasoning act."""
    if isinstance(observation, str):
        text = observation
    else:
        snapshot = copy.deepcopy(observation)
        if board == "structured" and isinstance(snapshot, dict):
            snapshot.pop("state_string", None)
        text = json.dumps(snapshot, default=convert_scalar)
    return f"Observation:\n{text}"


def _player_y(observation):
    if not isinstance(observation, dict):
        raise ValueError("reasoning trace needs an observation dict with state.player_states")
    state = observation.get("state")
    if not isinstance(state, dict) or "player_states" not in state:
        raise ValueError("reasoning trace needs state.player_states")
    value = state["player_states"]
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def build_reasoning_actor_prompt(
    context,
    current_y,
    goal_y=FREEWAY_GOAL_Y,
    thinking=True,
    token_guidance=None,
    response_tokens=None,
    evaluate_actions=False,
):
    # Same board reading as the System One actor. These sentences only change
    # the reply. Thinking on puts the plan in the trace and the letter in
    # the answer. The letter-only thinking-off reply is that letter alone.
    # The no-reasoning actor instead writes one compact entry per action
    # and ends on an ACTION line. Asking that path for a thinking trace
    # would put the trace in the answer, where the ACTION parse would fail.
    # Token guidance is the one-response path. The runner reveals that
    # response in chunks of `token_guidance` and does not call again until
    # the chunks are spent. `response_tokens` is the length of that whole
    # response, including reasoning.
    if evaluate_actions and thinking:
        raise ValueError("action evaluation requires thinking off")
    if evaluate_actions and token_guidance is not None:
        raise ValueError("action evaluation does not use token guidance")
    base = build_actor_prompt(context, current_y, goal_y=goal_y)
    count = _validated_token_guidance(token_guidance, thinking)
    if thinking:
        if count is None:
            opening = "The game waits for this decision. Reason until the next move is clear.\n"
        else:
            if response_tokens is None:
                raise ValueError("response_tokens is required when token guidance is set")
            budget = int(response_tokens)
            if budget <= 0:
                raise ValueError("response_tokens must be a positive token count")
            if count > budget:
                raise ValueError("token_guidance cannot exceed response_tokens")
            opening = (
                f"The token budget is {budget} tokens, including reasoning.\n"
                f"This response is written once and revealed {count} tokens at a time.\n"
                "The world changes between those chunks, so another response is not "
                "written after every state change.\n"
                "Put the reasoning that should be used first at the beginning of "
                "the thinking trace.\n"
            )
        closing = (
            f"{opening}"
            "Put that reasoning in the thinking trace.\n"
            "The final answer must be exactly one letter: U, D, or S.\n"
            "Do not add any other word or punctuation to the final answer."
        )
    elif evaluate_actions:
        # The answer is the evaluation. Thinking stays off, so this text is
        # not a hidden trace and the runner does not reveal it as one.
        closing = (
            "The game waits for this decision. Reasoning is off.\n"
            "The legal actions are U, D, and S.\n"
            "Evaluate each legal action using the current observation.\n"
            "For each action:\n"
            "- Is the resulting position collision-free at the relevant next update?\n"
            "- Does it leave a viable continuation?\n"
            "Use compact entries, then output ACTION: <action>.\n"
            "Put ACTION: and one of U, D, or S alone on the last line."
        )
    else:
        closing = (
            "The game waits for this decision.\n"
            "If the context contains Revealed reasoning, that text is the only "
            "reasoning for this move. Do not add reasoning of your own.\n"
            "Do not explain the choice.\n"
            "Reply with exactly one letter: U, D, or S."
        )
    return f"{base}\n\n{closing}"


def _action_line_text(line):
    """Drop one wrapping emphasis pair so **ACTION: U** can be read."""
    text = line.strip()
    wrapped = _EMPHASIS_LINE.fullmatch(text)
    if wrapped:
        return wrapped.group("body").strip()
    return text


def parse_evaluated_action(response, error=None):
    """Return the letter on a finished ACTION line, or None.

    Entries may name U, D, and S. Those mentions are not the choice.
    Only a completed line that is `ACTION:` plus one letter is accepted.
    A bold or italic wrapper around that whole line is ignored. A reply
    cut off before that line is not a move. When more than one ACTION
    line is present, the last one is the choice.
    """
    if error is not None or not isinstance(response, dict):
        return None
    message = response.get("message")
    if not isinstance(message, dict) or response.get("done_reason") != "stop":
        return None
    content = message.get("content", "")
    if not isinstance(content, str):
        return None
    chosen = None
    for line in content.splitlines():
        match = _ACTION_LINE.fullmatch(_action_line_text(line))
        if match:
            chosen = match.group(1).upper()
    return chosen


def _add_counts(left, right):
    if left is None and right is None:
        return None
    return (left or 0) + (right or 0)


def _with_reasoning_trace(plan, answer):
    """Keep the hidden trace and the later letter as one logged result.

    The runner stores `last_result`. The decision itself is parsed from the
    answer call, whose content is the only text `parse_action` will accept.
    """
    return GenerationResult(
        prompt=answer.prompt,
        max_tokens=answer.max_tokens,
        think=True,
        payload={"reasoning": plan.payload, "answer": answer.payload},
        response={"reasoning": plan.response, "answer": answer.response},
        error=answer.error or plan.error,
        content=answer.content or "",
        thinking=plan.thinking or "",
        done_reason=answer.done_reason,
        output_tokens=_add_counts(plan.output_tokens, answer.output_tokens),
        input_tokens=_add_counts(plan.input_tokens, answer.input_tokens),
        latency_seconds=plan.latency_seconds + answer.latency_seconds,
    )


class ReasoningActorAgent:
    """Choose U / D / S from a built context string with the reasoning model."""

    def __init__(
        self,
        client,
        max_tokens=REASONING_ACTOR_MAX_TOKENS,
        thinking=True,
        fallback_action=FALLBACK_ACTION,
        token_guidance=None,
        board="full",
        evaluate_actions=False,
    ):
        if fallback_action not in {"U", "D", "S"}:
            raise ValueError("fallback_action must be U, D, or S")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive token count")
        if evaluate_actions and thinking:
            raise ValueError("action evaluation requires thinking off")
        # Validate before the first act, including the thinking requirement.
        self.token_guidance = _validated_token_guidance(token_guidance, thinking)
        if evaluate_actions and self.token_guidance is not None:
            raise ValueError("action evaluation does not use token guidance")
        self.client = client
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.evaluate_actions = evaluate_actions
        self.board = board
        self.fallback_action = fallback_action
        self.last_result = None
        self.last_action_source = None
        # One entry per evaluation call this turn: the result and the letter
        # parsed from it, or None when that reply was not a move.
        self.last_attempts = []

    def think(self, observation) -> str:
        """Write one response. The runner reveals it in time-pressure chunks.

        This does not choose the move for later states. Each revealed chunk
        is given to a thinking-off `act` call.
        """
        if self.token_guidance is None:
            raise RuntimeError("think() requires token guidance")
        context = _live_context(observation, board=self.board)
        prompt = build_reasoning_actor_prompt(
            context,
            _player_y(observation),
            thinking=True,
            token_guidance=self.token_guidance,
            response_tokens=self.max_tokens,
        )
        self.last_result = self.client.call_reasoning_model(
            prompt, max_tokens=self.max_tokens, think=True,
        )
        return reasoning_trace(self.last_result)

    def _act_from_evaluation(self, prompt) -> str:
        """Read an ACTION line, asking again when the reply does not parse.

        The same prompt is sent at most EVALUATION_PARSE_RETRIES more times.
        A request error stops the sequence. Every call is stored on
        last_attempts so the runner can write the retries into the step.
        """
        for _ in range(EVALUATION_PARSE_RETRIES + 1):
            result = self.client.call_reasoning_model(
                prompt, max_tokens=self.max_tokens, think=False,
            )
            self.last_result = result
            if result.error is not None:
                self.last_attempts.append({"parsed_action": None, "result": result})
                break
            parsed = parse_evaluated_action(result.response, result.error)
            self.last_attempts.append({"parsed_action": parsed, "result": result})
            if parsed is not None:
                self.last_action_source = "actor"
                return parsed
        self.last_action_source = "fallback"
        return self.fallback_action

    def act(self, context: str, current_y: int, goal_y: int = FREEWAY_GOAL_Y) -> str:
        """Ask Qwen for one action. Fall back to S if the reply is not a letter.

        A guided run does not call this to write the trace. The letter call
        sees only the chunk already revealed. The no-reasoning evaluation
        retries a reply that has no ACTION line before using the fallback.
        """
        self.last_attempts = []
        prompt = build_reasoning_actor_prompt(
            context,
            current_y,
            goal_y=goal_y,
            thinking=self.thinking,
            evaluate_actions=self.evaluate_actions,
        )
        if self.evaluate_actions:
            return self._act_from_evaluation(prompt)
        self.last_result = self.client.call_reasoning_model(
            prompt, max_tokens=self.max_tokens, think=self.thinking,
        )
        # The letter-only paths still require the whole reply to be U, D, or S.
        parsed = parse_action(self.last_result.response, self.last_result.error)
        if parsed is not None:
            self.last_action_source = "actor"
            return parsed
        # A long think can exhaust num_predict before Qwen writes the letter.
        # Ask once more with reasoning off. Do not retry a failed request,
        # and do not retry prose: that reply already chose not to answer
        # with a bare letter.
        if (
            self.thinking
            and self.last_result.error is None
            and not (self.last_result.content or "").strip()
        ):
            answer_prompt = (
                f"{prompt}\n\n"
                "The hidden reasoning produced no final answer. "
                "Reasoning is off. Reply with only U, D, or S."
            )
            answer = self.client.call_reasoning_model(
                answer_prompt,
                max_tokens=min(self.max_tokens, ANSWER_MAX_TOKENS),
                think=False,
            )
            plan = self.last_result
            self.last_result = _with_reasoning_trace(plan, answer)
            parsed = parse_action(answer.response, answer.error)
            if parsed is not None:
                self.last_action_source = "actor"
                return parsed
        self.last_action_source = "fallback"
        return self.fallback_action

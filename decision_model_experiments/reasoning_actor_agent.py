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
default. `--thinking off` asks the same `qwen3:8b` model for the letter
only, with no thinking trace. The final answer must be exactly U, D, or
S. A failed or unparsable reply falls back to S and stays on `last_result`.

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
- `DIRECT_ACTOR_MAX_TOKENS` (16) is the default ceiling when thinking is
  off. The reply is one letter.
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
):
    # Same board reading as the System One actor. These sentences only change
    # the reply: the game waits, and the chat content is parsed as one letter.
    # Thinking off must not ask for a trace, or Qwen writes that trace into
    # the answer and the letter parse fails.
    # Token guidance is the one-response path. The runner reveals that
    # response in chunks of `token_guidance` and does not call again until
    # the chunks are spent. `response_tokens` is the length of that whole
    # response, including reasoning.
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
    else:
        closing = (
            "The game waits for this decision.\n"
            "If the context contains Revealed reasoning, that text is the only "
            "reasoning for this move. Do not add reasoning of your own.\n"
            "Do not explain the choice.\n"
            "Reply with exactly one letter: U, D, or S."
        )
    return f"{base}\n\n{closing}"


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
    ):
        if fallback_action not in {"U", "D", "S"}:
            raise ValueError("fallback_action must be U, D, or S")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive token count")
        # Validate before the first act, including the thinking requirement.
        self.token_guidance = _validated_token_guidance(token_guidance, thinking)
        self.client = client
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.board = board
        self.fallback_action = fallback_action
        self.last_result = None
        self.last_action_source = None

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

    def act(self, context: str, current_y: int, goal_y: int = FREEWAY_GOAL_Y) -> str:
        """Ask Qwen for one action. Fall back to S if the reply is not a letter.

        A guided run does not call this to write the trace. The letter call
        sees only the chunk already revealed.
        """
        prompt = build_reasoning_actor_prompt(
            context,
            current_y,
            goal_y=goal_y,
            thinking=self.thinking,
        )
        self.last_result = self.client.call_reasoning_model(
            prompt, max_tokens=self.max_tokens, think=self.thinking,
        )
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

# Turn an observation into reusable advice about traffic near the player.
# Import AdvisorAgent(client) and call advise(observation). The model may use a
#   private trace, but this interface returns final advice and keeps the underlying
#   result for logging.
# Tests: tests/test_advisor_agent.py and tests/test_experiment_runner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/61

"""Advise a Freeway decision model with a lookahead forecast for this board.

The advisor is not the decision model. It does not choose or execute U / D / S.
It may reason with thinking on or write the advice directly. The runner shows
the decision model only the final answer. The hidden reasoning trace stays in
`advisor.last_result` for the log. With thinking on, the token budget is spent
on that hidden trace first. If it is used up before an answer is written,
`advise` asks once more with reasoning off and reveals that answer.

Import: `from decision_model_experiments.advisor_agent import AdvisorAgent`
Call: `AdvisorAgent(client, max_tokens=x, thinking=True).advise(observation) -> str`
`thinking=True` asks the reasoning model to plan in its hidden trace first.
`thinking=False` asks for the advice with reasoning off.
`advisor.last_result` is the full `GenerationResult` for tokens, latency, and failures.

The runner reveals that answer a few tokens at a time. When those tokens have
all been shown, it calls `advise` again on the new observation.

Tests: `python -m unittest tests.test_advisor_agent -v`
"""

import copy
import json

from decision_model_experiments.models import GenerationResult


def convert_scalar(value):
    # Observations can contain NumPy scalars; JSON needs plain Python values.
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def build_advisor_prompt(observation, board="full", max_tokens=None):
    # The final answer is the only text the decision model will see. It has
    # to forecast this board, because a restatement of the goal gives the
    # actor no hazard to act on. Cars move while that answer is read, so the
    # forecast is counted in turns and the soonest lane comes first.
    if isinstance(observation, str):
        observation_text = observation
    else:
        snapshot = copy.deepcopy(observation)
        if board == "structured" and isinstance(snapshot, dict):
            snapshot.pop("state_string", None)
        observation_text = json.dumps(snapshot, default=convert_scalar)
    budget = ""
    if max_tokens is not None:
        budget = (
            f"The token budget is {int(max_tokens)} tokens, shared by any "
            "hidden reasoning and the final answer. "
        )
    return f"""You advise the decision model about this Freeway board. You do not choose an action letter. The decision model sees only your final answer, never a reasoning trace, and it reads that answer from the first word while the cars keep moving.
Read this observation and think several turns ahead. For the player's current lane and the lanes above it, use each car's lane, direction, speed, length, and wrap to say when its body will cover x=0 and when that lane will be clear. Count those turns from this snapshot. Put the soonest hazard first, then the next lane up.
Name the lane, direction, speed, and the number of turns until the crossing point is blocked or clear. A forecast may say that a lane stays blocked, opens after a number of turns, or that a car far from x=0 will wrap onto it.
Do not restate the goal, the scoring rule, or a general list of failure modes. Do not output U, D, or S as a chosen action. The decision model chooses the letter from your forecast and the live board.
How to read the observation JSON:
The object has state_string, game_turn, and state.
state.player_states is the player's y. 0 is the start below the road, 1 through 8 are the lanes from bottom to top, and 9 is the goal. The player stays at x=0.
Each car_states entry is [lane_y, head_x, direction, speed, length].
lane_y is that car's lane. head_x is its front, in units of 1/12 of a board column, not a column of the text drawing. x=0 is the player's crossing point. Positive head_x is to the right of the player. Negative head_x is to the left.
direction is "right" or "left". Speed is the positive distance moved per turn. length is how far the body extends behind the head.
For right-moving cars the tail is head_x-length; for left-moving cars it is head_x+length. The body covers the span from the tail to the head. Cars wrap around the board. A car hits the player when that span covers x=0 in the player's lane after the cars move.
In state_string the first line is y=9 and the last line is y=0; P on the last line is the start. The drawing and the numbers are the same moment. Use the numbers to predict the next several turns.
game_turn is how many turns have already been played.
U increases player y by 1; D decreases it by 1; S leaves it unchanged.
The player moves before cars move and collisions are checked. Reaching y=9 ends the episode before the cars move. Otherwise each car moves by its speed, then a collision is checked. A lane is safe to occupy when no car body will cover x=0 there after the player moves and each car then moves by its speed. A head on x=0 now can leave x=0 after it moves. A head far from x=0 can wrap onto x=0.
Each lane's direction, speed, and length stay fixed until a collision. Use those to count how the gaps open and close.
The player starts at y=0. The episode ends on reaching y=9 or after 100 turns.
Time is limited. {budget}The first sentences are the ones that get read, so spend them on the forecast for this board. Later sentences are often cut off.

Observation:
{observation_text}

Start the final answer with the soonest lane forecast. The rest may be cut off."""


def final_advice(result):
    """Text the runner reveals. The decision model does not see `thinking`."""
    if result is None:
        return ""
    return (result.content or "").strip()


def _add_counts(left, right):
    if left is None and right is None:
        return None
    return (left or 0) + (right or 0)


def answer_after_truncated_reasoning(plan, answer, max_tokens):
    """Log the hidden trace and the later answer as one advisor result.

    The reasoning call can exhaust `num_predict` before Qwen writes `content`.
    The answer call is a second request with reasoning off. The decision model
    still sees only `content`.
    """
    return GenerationResult(
        prompt=answer.prompt,
        max_tokens=max_tokens,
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


class AdvisorAgent:
    """Generate a lookahead forecast for one Freeway observation."""

    def __init__(self, client, max_tokens, thinking=True, board="full"):
        # `thinking` selects a reasoning call or a direct answer. The actor
        # still receives only `content` in either case.
        self.client = client
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.board = board
        self.last_result = None

    def advise(self, observation) -> str:
        """Ask the model for advice. Return the final answer only."""
        prompt = build_advisor_prompt(
            observation, board=self.board, max_tokens=self.max_tokens,
        )
        self.last_result = self.client.call_reasoning_model(
            prompt, max_tokens=self.max_tokens, think=self.thinking,
        )
        # Thinking on writes the plan into `thinking` and the advice into
        # `content`. A small budget often ends inside the plan, which leaves
        # the decision model with nothing to read. Ask for the answer once
        # more with reasoning off. Do not reveal the plan.
        if (
            self.thinking
            and self.last_result.error is None
            and not final_advice(self.last_result)
        ):
            answer_prompt = (
                f"{prompt}\n\n"
                "The hidden reasoning produced no final answer. "
                "Reasoning is off. Write only the final advice now."
            )
            answer = self.client.call_reasoning_model(
                answer_prompt, max_tokens=self.max_tokens, think=False,
            )
            self.last_result = answer_after_truncated_reasoning(
                self.last_result, answer, self.max_tokens,
            )
        return final_advice(self.last_result)

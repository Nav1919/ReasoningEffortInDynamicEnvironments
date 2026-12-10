# Select U, D, or S from runner-provided context using the System One client.
# Import ActorAgent(client) and call act(context, current_y). The input is the
#   assembled board and any visible advice. The result records the action or fallback
#   and retains the model reply.
# Tests: tests/test_actor_agent.py and tests/test_experiment_runner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/57

"""Choose a Freeway action from a runner-built context.

The actor is the System One decision model. It does not know the
experimental `context_mode`; the runner already assembled the context string.

Import: `from decision_model_experiments.actor_agent import ActorAgent`
Call: `ActorAgent(client).act(context, current_y) -> "U"|"D"|"S"`
`actor.last_result` is the full `GenerationResult` for tokens, latency, and failures.
`actor.last_action_source` is `"actor"` on a parsed letter, otherwise `"fallback"`.

Tests: `python -m unittest tests.test_actor_agent -v`
"""

from decision_model_experiments.models import parse_action


FALLBACK_ACTION = "S"
DECISION_ACTIONS = ("U", "D", "S")
# Freeway's goal row. The player starts at y=0 and finishes by reaching y=9.
FREEWAY_GOAL_Y = 9


def build_actor_prompt(context, current_y, goal_y=FREEWAY_GOAL_Y):
    # Ask for one letter. Do not mention context_mode; the runner already
    # chose what to put in `context`. The JSON is the only board description,
    # and the choice is based on where those blocks move next.
    # Restate the goal and the live y on every turn so the choice stays
    # anchored to the current position, not the starting line.
    current_y = int(current_y)
    goal_y = int(goal_y)
    return f"""The ultimate goal is to reach y={goal_y} by making forward progress. You are at y={current_y}.
Balance that progress against avoiding cars. Avoiding a car keeps lanes already gained. It does not replace reaching y={goal_y}. While you are below y={goal_y}, U is the only move that gains a lane toward y={goal_y}, so choose it when the lane above is open. U into a block throws away the lanes already gained and makes the goal harder.
D spends one lane of that progress to get out of the way. Choose D when U would hit a block and stepping back avoids it; the lane you give up is the cost of keeping the rest. Use S when U would hit and the current lane stays clear, because D would spend progress you do not need to give up. Waiting below y={goal_y} until the episode ends loses.
U increases y by 1. D decreases y by 1. S leaves y unchanged.
When the context contains Advice, take that advice into account. It describes which gaps open, which gaps close, and which cars wrap onto x=0. The JSON is the current board. If the advice and the JSON disagree about a position, follow the JSON for this turn.
How to read the JSON:
state.player_states is the player's current y. 0 is the start below the road, 1 through 8 are the lanes from bottom to top, and {goal_y} is the goal above the road. The player stays at x=0.
Each state.car_states entry is one block: [lane_y, head_x, direction, speed, length].
lane_y is the block's lane. head_x is its front, in units of 1/12 of a board column, not a column of the text drawing. x=0 is the player's crossing point. Positive head_x is to the right of the player. Negative head_x is to the left.
direction is "right" or "left". speed is how far the block moves each turn, given as a positive distance. length is how far the body extends behind the head.
The tail is head_x-length for "right" and head_x+length for "left". The body covers the span from the tail to the head. A block hits the player when that span covers x=0 in the player's lane after the blocks move.
In state_string the first line is y={goal_y} and the last line is y=0. P marks the player. The drawing and the numbers are the same moment.
game_turn is how many turns have already been played. The episode ends on reaching y={goal_y} or after 100 turns.
The player moves first. Reaching y={goal_y} ends the episode before the blocks move. Otherwise each block then moves by its speed in its direction and can wrap around the board, and the hit is checked after that move. A head on x=0 now can leave x=0 after it moves. A head far from x=0 can wrap onto x=0.
Use the JSON to see where each block will go in the future, and base the decision on that.
Choose U, D, or S.

Context:
{context}"""


class ActorAgent:
    """Choose U / D / S from a built context string."""

    def __init__(self, client, max_tokens=8, fallback_action=FALLBACK_ACTION):
        if fallback_action not in {"U", "D", "S"}:
            raise ValueError("fallback_action must be U, D, or S")
        self.client = client
        self.max_tokens = max_tokens
        self.fallback_action = fallback_action
        self.last_result = None
        self.last_action_source = None

    def act(self, context: str, current_y: int, goal_y: int = FREEWAY_GOAL_Y) -> str:
        """Ask the System One model for one action. Fall back to S if invalid."""
        prompt = build_actor_prompt(context, current_y, goal_y=goal_y)
        # One forward pass over U, D, and S. No chat generation and no thinking.
        self.last_result = self.client.call_decision_model(prompt, DECISION_ACTIONS)
        parsed = parse_action(self.last_result.response, self.last_result.error)
        if parsed is None:
            # Preserve the failed or unparsable reply; the environment still needs an action.
            self.last_action_source = "fallback"
            return self.fallback_action
        self.last_action_source = "actor"
        return parsed
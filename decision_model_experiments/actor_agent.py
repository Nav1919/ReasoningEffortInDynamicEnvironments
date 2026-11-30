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
    return f"""The goal is to get to y={goal_y}, you are currently at y={current_y}.
Balance U, D, and S between making forward progress and avoiding obstacles.
U is the only move that gains a lane toward y=9, so choose it when the lane above is open. U into a block throws away the lanes already gained and makes the goal harder.
D spends one lane of that progress to get out of the way. Choose D when U would hit a block and stepping back avoids it; the lane you give up is the cost of keeping the rest. Use S when U would hit and the current lane stays clear, because D would spend progress you do not need to give up.
U increases y by 1. D decreases y by 1. S leaves y unchanged. 
Read the JSON below. state.player_states is the player's current y. 
Each state.car_states entry is one block: [lane_y, head_x, direction, speed, length]. 
lane_y is the block's lane. head_x is its front. The player is at x=0. 
direction is "right" or "left". speed is how far the block moves each turn. 
length is how far the body extends behind the head. 
The tail is head_x-length for "right" and head_x+length for "left".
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
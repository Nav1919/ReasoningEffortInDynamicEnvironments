# Generate the reasoning trace used by the runner’s observer mode.
# Import ObserverAgent(client) and call think(observation). The runner controls how
#   much of the returned trace the actor sees. The client is injectable for offline
#   tests.
# Tests: tests/test_observer_agent.py and tests/test_experiment_runner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/40,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/54

"""Turn a Freeway observation into reusable reasoning advice.

The observer is not the decision model. It writes reasoning only; it does not
choose or execute U / D / S. The written trace is a short set of tips that
should stay useful after the cars move. The runner later reveals this text
to the actor a few tokens at a time.

Import: `from decision_model_experiments.observer_agent import ObserverAgent`
Call: `ObserverAgent(client, max_tokens=x).think(observation) -> str`
`think` returns thinking plus content so a Qwen think-on call with empty
`content` still yields a revealable trace. `observer.last_result` is the
full `GenerationResult` for tokens, latency, and failures.

Tests: `python -m unittest tests.test_observer_agent -v`
"""

import copy
import json

def convert_scalar(value):
    # Observations can contain NumPy scalars; JSON needs plain Python values.
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def build_observer_prompt(observation, board="full", max_tokens=None):
    # Same Freeway mechanics as the live runner, but ask for reasoning only.
    # Do not request an action letter; the actor, not this agent, chooses U/D/S.
    # The trace is cut off at the token budget and read from the first word
    # while cars move, so the opening must be tips that still apply to later
    # states. A next step for this snapshot is stale before it can be used.
    if isinstance(observation, str):
        observation_text = observation
    else:
        snapshot = copy.deepcopy(observation)
        if board == "structured" and isinstance(snapshot, dict):
            snapshot.pop("state_string", None)
        observation_text = json.dumps(snapshot, default=convert_scalar)
    budget = ""
    if max_tokens is not None:
        budget = f"The token budget is {int(max_tokens)} tokens. "
    return f"""The objective is to CROSS, not to survive at the starting line. Staying forever loses at turn 100. Reason about making upward progress when a lane will stay clear; waiting or stepping back is only how to avoid a car. S is not automatically safe in a traffic lane. Waiting forever for a perfectly certain crossing fails.
Play Freeway. Plan ahead from this observation, then write a small amount of advice the decision model can reuse after the board changes; do not choose an action letter.
Reach y=9 from y=0 while avoiding cars in lanes y=1 through y=8.
U increases player y by 1; D decreases it by 1; S leaves it unchanged.
The player stays at x=0. player_states is player y.
Each car_states entry is [lane_y, head_x, direction, speed, length].
Positions, speed, and length use units of 1/12 of a board column.
Speed is the positive distance moved per turn.
For right-moving cars the tail is head_x-length; for left-moving cars it is head_x+length. Cars wrap around the board.
The player moves before cars move and collisions are checked.
A collision resets the player and traffic to their starting layout.
Score starts at 100 and falls by 1 each turn.
The episode ends on reaching the goal or after 100 turns.
In state_string the first line is y=9 and the last line is y=0; P on the last line is the start.
A step is safe when no car body covers x=0 in the lane the player will occupy after the player moves and the cars then move by their speed.
Time is limited. {budget}This reasoning is cut off when the token budget runs out, and it is read from the first word while the world steps and cars move.
Later sentences are often never seen, and they describe a board that has already changed.
The observation is one moment of a changing environment.
Head positions and the useful next step change on every step while this text is read, so do not name a next step for this snapshot, and do not tie the advice to the current head_x values.
Use the observation to look several turns ahead. Each lane's direction, speed, and length stay fixed until a collision, and those decide which gaps open and close as cars move and wrap.
Compress that lookahead into a few reusable tips. A tip may name a lane's direction, speed, and length. It must still apply after the cars have moved: when a lane is safe to enter, when to wait a gap out, and when stepping back keeps progress that moving up would lose.
Write only those tips, and keep them short. Do not restate the goal, re-derive the board orientation, or narrate this frame.
Write reasoning only. Do not output U, D, or S as a chosen action.

Observation:
{observation_text}

Start with those reusable tips. The rest may be cut off."""


def reasoning_trace(result):
    """Text the runner reveals. Qwen with thinking on writes into `thinking`
    first; `content` is often empty when `x` is small or the budget hits
    `length`. Use both, thinking first, and do not drop a truncated trace.
    """
    if result is None:
        return ""
    parts = []
    thinking = (result.thinking or "").strip()
    content = (result.content or "").strip()
    if thinking:
        parts.append(thinking)
    if content:
        parts.append(content)
    return "\n".join(parts)


class ObserverAgent:
    """Generate a reasoning trace from one Freeway observation."""

    def __init__(self, client, max_tokens, thinking=True, board="full"):
        self.client = client
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.board = board
        self.last_result = None

    def think(self, observation) -> str:
        """Ask the reasoning model for a trace. Return thinking and/or content."""
        prompt = build_observer_prompt(
            observation, board=self.board, max_tokens=self.max_tokens,
        )
        self.last_result = self.client.call_reasoning_model(
            prompt, max_tokens=self.max_tokens, think=self.thinking,
        )
        # Keep last_result for logging. Do not parse U/D/S from this text.
        return reasoning_trace(self.last_result)
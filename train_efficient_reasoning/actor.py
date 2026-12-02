"""Non-thinking Qwen actor with the frozen 266-run prompt.

Import Actor(model="qwen3:8b"); call act(observation, revealed_reasoning).
Returns U/D/S; last_result retains the exact request/response and usage.
Only the model name and optional test transport are injectable, not prompts.
Tests: python -m unittest train_efficient_reasoning.tests.test_baselines -v.
Prompt provenance and frozen settings: this package's README.md.
"""

import hashlib

from decision_model_experiments.experiment_runner import build_actor_context
from decision_model_experiments.models import ModelClient, ModelConfig, parse_action


DEFAULT_MODEL = "qwen3:8b"
MODEL_SEED = 0
NUM_CTX = 16384
TEMPERATURE = 0.6
TIMEOUT_SECONDS = 1800
MAX_TOKENS = 16
PROMPT_VERSION = "266-brief-cutoff-independent-v1"
PROMPT_SOURCE_COMMIT = "e6225f649c2ad804e11c8643400b8860c11368b0"
BASE_PROMPT = """Play Freeway from the live state below. Player y={current_y}; goal y={goal_y}. Choose U, D, or S.

Context:
{context}

Decide from the CURRENT state above. The earlier revealed trace describes an OLD snapshot. Reuse its method, but ignore its old move suggestions and old car positions.
Maximize R = 3*(100-t) + y_max - 2*n_collisions. t is turns to crossing, or 100 on timeout. Collisions subtract 2 and erase progress. A short safe wait beats a collision reset. The aim is a fast collision-free crossing.
U increases y by 1, D decreases y by 1, S stays. The player is at x=0. The player moves first, then cars move, then collision is checked. Reaching the goal wins immediately.
state.player_states is current y. Each car is [lane_y, head_x, direction, speed, length]. Units are twelfths of a board column. A right-moving body is [head_x-length, head_x]; a left-moving body is [head_x, head_x+length]. Predict the NEXT head by adding speed for right or subtracting speed for left. Cars wrap at the board edges; the drawing shows the same current instant.
Use the CURRENT state and every car in each destination lane:
1. For U, inspect ONLY lane current_y+1. Away from wrapping, a right-moving car hits if 0 <= head_x+speed <= length. A left-moving car hits if -length <= head_x-speed <= 0. If ANY car hits, U is blocked. Do NOT output U into a blocked lane.
2. Check the current lane the same way. If U is blocked but the current lane stays clear, output S.
3. If U is blocked and staying also collides, check the lane below; output D if retreat avoids the hit.
4. If U is clear, advance U. Safety uses the next traffic position, not the current drawing alone. Never assume U is safe merely because it moves toward the goal.
No fixed route, lane sequence, or seed-specific rule is supplied. Return exactly one action letter without explanation."""
ACTOR_SUFFIX = """

The game waits for this decision.
Use the revealed trace with the CURRENT JSON. Do not follow stale action suggestions. Check every car in the destination lane after its motion; if any body includes x=0, that move collides. Pick the earliest safe progress, or a safe wait or retreat when blocked.
Do not explain the choice.
Reply with exactly one letter: U, D, or S."""
PROMPT_SHA256 = hashlib.sha256((BASE_PROMPT + ACTOR_SUFFIX).encode()).hexdigest()


def make_client(model, transport=None):
    """Keep sampling and context fixed while allowing a different model tag."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty Ollama model name")
    return ModelClient(ModelConfig(
        reasoning_model=model, seed=MODEL_SEED, temperature=TEMPERATURE,
        num_ctx=NUM_CTX, timeout_seconds=TIMEOUT_SECONDS,
    ), post_json_fn=transport)


def base_prompt(context, current_y):
    return BASE_PROMPT.format(context=context, current_y=int(current_y), goal_y=9)


class Actor:
    """One letter per live observation; no hidden thinking or action evaluation."""

    def __init__(self, model=DEFAULT_MODEL, *, transport=None):
        self.model = model
        self.client = make_client(model, transport)
        self.last_result = None
        self.last_action_source = None
        self.last_context = ""
        self.last_prompt = ""

    def act(self, observation, revealed_reasoning=""):
        # The live state is always included. Revealed text is advice from an
        # older snapshot, never an action lookup or an environment override.
        self.last_result = None
        self.last_context = build_actor_context(
            "reasoning", revealed_reasoning, observation, board="structured",
        )
        self.last_prompt = base_prompt(
            self.last_context, observation["state"]["player_states"],
        ) + ACTOR_SUFFIX
        self.last_result = self.client.call_reasoning_model(
            self.last_prompt, max_tokens=MAX_TOKENS, think=False,
        )
        action = parse_action(self.last_result.response, self.last_result.error)
        self.last_action_source = "actor" if action else "fallback"
        return action or "S"

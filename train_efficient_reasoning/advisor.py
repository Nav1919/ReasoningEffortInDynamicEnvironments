"""Reasoning Qwen advisor with a frozen, cutoff-independent prompt.

Import Advisor(model="qwen3:4b"); call think(observation, action_history) for
thinking plus final content. No move is executed here. last_result retains full
evidence, including truncated or failed generations. The runner owns trace
revelation. action_history is the actions already executed, not a suggestion.
Tests: python -m unittest train_efficient_reasoning.tests.test_baselines -v.
Prompt provenance and target-versus-hard-budget semantics: README.md.
"""

import hashlib

from decision_model_experiments.experiment_runner import format_observation_text
from decision_model_experiments.observer_agent import reasoning_trace
from train_efficient_reasoning.actor import DEFAULT_MODEL, BASE_PROMPT, base_prompt, make_client


MAX_TOKENS = 8192
HISTORY_LIMIT = 3
HISTORY_SECTION = """

Past actions already taken, oldest first. These are previous actions, included so you can tell what worked and what did not. Each line gives the action, the player y it was taken from, and whether that step collided. A collision means that move did not work from that y. No collision means that move did not hit from that y. Do not infer that an action is good or bad solely because it appears in this history. The same letter can be right or wrong on the current board. Decide from the current state.
{lines}"""
ADVISOR_SUFFIX = """

Target at most 20 words TOTAL, including the entire thinking trace and the answer. Stop immediately after the decisive check.
This response is written once and revealed in chunks.
The world changes between those chunks, so another response is not written after every state change.
Immediately compute whether the next lane contains a car body at x=0 AFTER traffic moves. State the decisive calculation and the best current move first. Think only about the closest relevant car; do not enumerate cars or discuss board width. All thinking and output together should fit in 20 words. No preamble, no restated rules, no full route, no speculation. Stop after one decisive calculation. The actor will recheck future states. Put the reasoning that should be used first at the beginning of the thinking trace.
Put that reasoning in the thinking trace.
The final answer must be exactly one letter: U, D, or S.
Do not add any other word or punctuation to the final answer."""
PROMPT_SHA256 = hashlib.sha256(
    (BASE_PROMPT + HISTORY_SECTION + ADVISOR_SUFFIX).encode()
).hexdigest()


def format_action_history(action_history):
    """Format at most the last three executed actions for the reasoner prompt."""
    records = list(action_history or [])[-HISTORY_LIMIT:]
    lines = []
    for record in records:
        action = record["action"]
        if action not in {"U", "D", "S"}:
            raise ValueError("action history entry must use U, D, or S")
        if type(record["collision"]) is not bool:
            raise ValueError("collision must be a bool")
        collision = "yes" if record["collision"] else "no"
        lines.append(f"- action={action}, y={int(record['y'])}, collision={collision}")
    return HISTORY_SECTION.format(lines="\n".join(lines) if lines else "- none")


class Advisor:
    """Generate one complete trace from a snapshot; do not reveal or execute it."""

    def __init__(self, model=DEFAULT_MODEL, *, transport=None):
        self.model = model
        self.client = make_client(model, transport)
        self.last_result = None
        self.last_prompt = ""

    def think(self, observation, action_history=None):
        # Preserve truncated hidden thinking: a short/empty final answer does
        # not mean the reasoning trace is short or empty. History is evidence
        # of executed outcomes, not an action the model should copy.
        self.last_result = None
        context = "Observation:\n" + format_observation_text(observation, board="structured")
        self.last_prompt = base_prompt(
            context, observation["state"]["player_states"],
        ) + format_action_history(action_history) + ADVISOR_SUFFIX
        self.last_result = self.client.call_reasoning_model(
            self.last_prompt, max_tokens=MAX_TOKENS, think=True,
        )
        return reasoning_trace(self.last_result)

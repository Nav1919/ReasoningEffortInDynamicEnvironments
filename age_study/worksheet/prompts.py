# Apply the worksheet response contract and optional training examples to the existing board
# prompt.
# Import build_prompt(observation, mode, examples=None). worksheet_v1.txt supplies the canonical
# instructions.
# Tests: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Tests: age_study/worksheet/tests/test_thinking_budget.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).

"""Build worksheet prompts. Import build_prompt(observation, mode, examples=None).
Inputs: an observation, worksheet/thinking mode, and optional rendered examples.
Output: the actor prompt with its reply instructions replaced by the worksheet.
"""

from pathlib import Path

from age_study.common import build_prompt as build_actor_prompt
from age_study.worksheet.config import THINKING_VARIANTS


INSTRUCTIONS = Path(__file__).with_name("worksheet_v1.txt")


def build_prompt(observation, mode, examples=None):
    if mode not in ("worksheet", "thinking", *THINKING_VARIANTS):
        raise ValueError(f"Unknown worksheet mode: {mode}")
    thinking = mode != "worksheet"
    original = build_actor_prompt(observation, thinking=thinking)
    # The actor appends one final paragraph of reply rules in either mode.
    original = original.rsplit("\n\n", 1)[0]
    mode_text = (
        "You may think freely in the thinking trace. End your visible answer with the four-line worksheet block."
        if thinking else
        "Reply with only the four-line worksheet block."
    )
    parts = [original, INSTRUCTIONS.read_text(encoding="utf-8").strip(), mode_text]
    if examples:
        parts.extend(("Worked examples on other boards:\n\n" + "\n\n".join(examples),
                      "Now answer for the original observation above."))
    return "\n\n".join(parts)

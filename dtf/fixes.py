# Apply interventions without changing the input setup. Worked examples come
# from the training split so evaluation boards cannot inform a repair prompt.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Define the five Freeway interventions. Import Setup, MENU, apply_fix.
Inputs: immutable setup and menu choice. Output: a new setup and train-only examples.
"""
import json
from dataclasses import dataclass, replace

from age_study import common, replay
from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.examples import render_worksheet
from age_study.worksheet.grade import preferred_move

from .boards import get_boards
from .probes import forecast, reading

MENU = {
    "board_format": "Switch the board representation from JSON to lanes.",
    "worksheet_procedure": "Add a check sequence to the existing worksheet.",
    "targeted_example": "Add one worked train example for the diagnosed category.",
    "binding": "Execute the move selected by the worksheet's own safety labels.",
    "thinking_mode": "Use thinking off at 250 tokens per turn.",
}


@dataclass(frozen=True)
class Setup:
    board_format: str = "json"
    worksheet_procedure: bool = False
    targeted_example: str | None = None
    binding: bool = False
    thinking_mode: int | None = None


def apply_fix(setup, fix, category=None):
    values = dict(board_format="lanes", worksheet_procedure=True,
                  targeted_example=category or "safe_move", binding=True, thinking_mode=250)
    if fix not in MENU:
        raise ValueError(f"Off-menu fix: {fix}")
    return replace(setup, **{fix: values[fix]})


def _timing_example(board, truth, category):
    rate, age = map(int, category.split("/"))
    env, _ = common.make_env(board["difficulty"], board["seed"], board["prefix"])
    move = preferred_move({key: line["safety"] for key, line in truth.items()})
    for delay in (1, 2):
        horizon = age + delay + 1 + common.HORIZON_AFTER_ACTION
        timely = replay.evaluate(env, board["y"], age, move, horizon)["utility"]
        late = replay.evaluate(env, board["y"], age + delay, move, horizon)["utility"]
        if timely > late:
            return (f"In this TRAIN board at age {age}, {rate * delay} generated tokens at "
                    f"{rate} tokens per turn cause {delay} additional wait turns. "
                    f"Replaying {move} with that wait loses {timely - late} lanes "
                    "compared with immediate execution at the same age and horizon.")
    return None


def worked_example(setup):
    category = setup.targeted_example
    if category is None:
        return None
    timing_category = category in {f"{rate}/{age}" for rate in common.RATES for age in common.AGES}
    for board in get_boards("train"):
        truth = true_worksheet(board["observation"])
        heading = f"TRAIN worked example {board['id']} ({category})"
        if category in reading.KINDS:
            item = reading.questions(board).get(category)
            if item:
                question, answer = item
                return heading + "\n" + reading.prompt(board, setup.board_format, category, question) + (
                    "\nWorked answer: " + json.dumps({"answer": answer}))
        else:
            lanes = {line["lane"] for line in truth.values()} - {9}
            explanation = None
            if timing_category:
                explanation = _timing_example(board, truth, category)
                matches = explanation is not None
            elif category in forecast.CATEGORIES:
                matches = any(car[0] in lanes and forecast.car_type(car) == category
                              for car in reading.cars(board))
            else:
                # A decision example demonstrates a safe alternative to unsafe U.
                matches = truth["U"]["safety"] == "UNSAFE" and any(
                    line["safety"] == "SAFE" for line in truth.values())
            if matches:
                parts = [heading, reading.render(board, setup.board_format), render_worksheet(truth)]
                if explanation:
                    parts.append(explanation)
                return "\n".join(parts)
    raise ValueError(f"No train example for {category}")

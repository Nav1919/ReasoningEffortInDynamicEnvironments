# Select seeded train-only examples that illustrate observable collision reasoning without
# introducing held-out content.
# Import pick_examples(snapshots, n=3, seed=0). Saved training snapshots become rendered
# worked-example text.
# Tests: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Render worked examples. Import pick_examples(snapshots, n=3, seed=0).
Input: TRAIN snapshots only, example count, and sampling seed.
Output: rendered examples covering an unsafe U and a slow car in a move's lane.
"""

import json
import random

from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.grade import MOVES, preferred_move


def render_worksheet(worksheet):
    lines = []
    for move in MOVES:
        entry = worksheet[move]
        cars = [
            f'car {index}: {car["span_now"]} -> {car["span_next"]}, covers 0? '
            f'{"yes" if car["covers_zero"] else "no"}'
            for index, car in enumerate(entry["cars"], 1)
        ]
        details = "; ".join(cars) or "no cars"
        lines.append(f'{move} -> lane {entry["lane"]}: {details} => {entry["safety"]}')
    answer = preferred_move({move: worksheet[move]["safety"] for move in MOVES})
    return "\n".join([*lines, f"Answer: {answer}"])


def _shows_slow_car(snapshot, worksheet):
    lanes = {move["lane"] for move in worksheet.values()} - {9}
    return any(lane in lanes and head is not None and speed <= 12
               for lane, head, _, speed, _ in snapshot["observation"]["state"]["car_states"])


def pick_examples(snapshots, n=3, seed=0):
    snapshots = list(snapshots)
    if any(snapshot["split"] != "train" for snapshot in snapshots):
        raise ValueError("Worked examples require TRAIN snapshots only.")
    if not 1 <= n <= len(snapshots):
        raise ValueError("Example count must be between 1 and the number of TRAIN snapshots.")
    worksheets = [true_worksheet(snapshot["observation"]) for snapshot in snapshots]
    unsafe = [index for index, truth in enumerate(worksheets) if truth["U"]["safety"] == "UNSAFE"]
    if not unsafe:
        raise ValueError("Worked examples require at least one TRAIN snapshot with U UNSAFE.")
    slow = [index for index, (snapshot, truth) in enumerate(zip(snapshots, worksheets))
            if _shows_slow_car(snapshot, truth)]
    if not slow:
        raise ValueError("Worked examples require a TRAIN snapshot with a slow car in a destination lane.")
    rng = random.Random(seed)
    if n == 1:
        unsafe = [index for index in unsafe if index in slow]
        if not unsafe:
            raise ValueError("A single worked example must show both U UNSAFE and a slow car.")
    indices = [rng.choice(unsafe)]
    if indices[0] not in slow:
        indices.append(rng.choice(slow))
    remaining = [index for index in range(len(snapshots)) if index not in indices]
    indices.extend(rng.sample(remaining, n - len(indices)))
    blocks = []
    for index in indices:
        snapshot = snapshots[index]
        state = json.dumps(snapshot["observation"]["state"], separators=(",", ":"))
        blocks.append(f'TRAIN example {snapshot.get("id", index)} (seed {snapshot["seed"]})\n'
                      f'Observation state: {state}\n{render_worksheet(worksheets[index])}')
    return blocks

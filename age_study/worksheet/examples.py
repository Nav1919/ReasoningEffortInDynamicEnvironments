"""Render worked examples. Import pick_examples(snapshots, n=3, seed=0).
Input: TRAIN snapshots only, example count, and sampling seed.
Output: rendered example strings, including an unsafe U example.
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
    rng = random.Random(seed)
    chosen = rng.choice(unsafe)
    indices = [chosen, *rng.sample([i for i in range(len(snapshots)) if i != chosen], n - 1)]
    blocks = []
    for index in indices:
        snapshot = snapshots[index]
        state = json.dumps(snapshot["observation"]["state"], separators=(",", ":"))
        blocks.append(f'TRAIN example {snapshot.get("id", index)} (seed {snapshot["seed"]})\n'
                      f'Observation state: {state}\n{render_worksheet(worksheets[index])}')
    return blocks

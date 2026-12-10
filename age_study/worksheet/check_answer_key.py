# Compare observation-only answers with pinned simulator transitions using saved development
# states.
# Run python -m age_study.worksheet.check_answer_key --help. Snapshot JSONL provides seed and
# prefix, and the checker reports per-split agreement.
# Tests: age_study/worksheet/tests/test_answer_key.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65).

"""Check worksheet collision labels against replayed Freeway states.

Run python -m age_study.worksheet.check_answer_key [snapshots.jsonl].
Input: snapshot JSONL (defaults to age_study/data/snapshots.jsonl).
Output: TRAIN/VAL match counts and up to ten full disagreements on stdout.
"""

import argparse
import json
from pathlib import Path

from age_study.common import make_env, player_y, step_outcome
from age_study.worksheet.answer_key import true_worksheet


SNAPSHOTS_PATH = Path(__file__).resolve().parents[1] / "data" / "snapshots.jsonl"
MOVES = "USD"


def load_snapshots(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def check_answer_key(snapshots):
    """Print and return counts and the first ten TRAIN/VAL disagreements."""
    boards = 0
    matches = dict.fromkeys(MOVES, 0)
    mismatches = []
    for snapshot in snapshots:
        if snapshot["split"].lower() not in ("train", "val"):
            continue
        observation = snapshot["observation"]
        worksheet = true_worksheet(observation)
        env, _ = make_env(snapshot["difficulty"], snapshot["seed"], snapshot["prefix"])
        boards += 1
        for move in MOVES:
            trial, collided, goal, done = step_outcome(env, move)
            if (worksheet[move]["safety"] == "UNSAFE") == collided:
                matches[move] += 1
            elif len(mismatches) < 10:
                mismatches.append({
                    "snapshot": {key: snapshot[key] for key in
                                 ("difficulty", "seed", "prefix", "split")},
                    "observation": observation,
                    "worksheet": worksheet,
                    "move": move,
                    "simulator": {
                        "collided": collided, "goal": goal, "done": done,
                        "player_y_after": player_y(trial),
                        "state_string_after": trial.state_string(),
                    },
                })

    if not boards:
        raise ValueError("Expected at least one TRAIN or VAL snapshot")

    total = len(MOVES) * boards
    matched = sum(matches.values())
    print(f"Boards checked: {boards}")
    print(f"Overall: {matched}/{total} ({matched / total:.2%})")
    for move, count in matches.items():
        print(f"{move}: {count}/{boards} ({count / boards:.2%})")
    for index, mismatch in enumerate(mismatches, 1):
        print(f"Mismatch {index}")
        print(mismatch["observation"]["state_string"], end="")
        print(json.dumps(mismatch, indent=2))

    return {"boards": boards, "matches": matches, "mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=SNAPSHOTS_PATH)
    args = parser.parse_args()
    result = check_answer_key(load_snapshots(args.path))
    return int(sum(result["matches"].values()) * 100 < 99 * len(MOVES) * result["boards"])


if __name__ == "__main__":
    raise SystemExit(main())

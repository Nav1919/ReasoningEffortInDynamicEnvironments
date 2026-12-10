# Read each saved board from the observation-age bank. Check its declared
# split against the seed split even when the caller requests a different split.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Read frozen snapshots with seed-based split validation.
Import get_boards(split). Input: train, val, or test. Output: snapshot records.
"""
import json
from pathlib import Path

from age_study.common import SPLITS, split_of

SNAPSHOTS = Path(__file__).resolve().parent.parent / "age_study/data/snapshots.jsonl"


def get_boards(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    boards = []
    with SNAPSHOTS.open() as stream:
        for line in stream:
            board = json.loads(line)
            actual = split_of(board["seed"])
            if actual != board["split"]:
                raise ValueError(f"Split mismatch for {board['id']}")
            if actual == split:
                boards.append(board)
    return boards

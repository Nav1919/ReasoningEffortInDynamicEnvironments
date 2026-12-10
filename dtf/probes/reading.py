# Measure whether equivalent board representations support accurate answers
# about occupancy, distance, counts, motion, and player position.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Tests: dtf/tests/test_runtime.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Probe board perception. Import run(boards, model_client, setup).
Inputs: Freeway snapshot records and model client. Output: reading score breakdowns.
Adapted from shohinirheasarkar/DiagnoseThenFix diagnose/probes.py (a23072bc)
and diagnose/render.py (3d97b405) on main.
"""
import json

from age_study.worksheet.answer_key import _car_spans

FORMATS = ("ascii", "coordinates", "prose", "lanes", "relations", "json")
DEFAULT_FORMATS = ("ascii", "lanes", "json")
KINDS = ("occupancy", "nearest", "count", "motion", "position")


def cars(board):
    return [car for car in board["observation"]["state"]["car_states"] if car[1] is not None]


def render(board, representation):
    y = board["y"]
    entries = cars(board)
    heading = f"Player lane {y}, x=0. Goal lane 9. Columns are 12 units apart."
    if representation == "json":
        return heading + "\n" + json.dumps({
            "player_lane": y, "cars": [
                dict(id=i, lane=l, head=h, direction=d, speed=s, length=n)
                for i, (l, h, d, s, n) in enumerate(entries)]
        })
    facts = []
    for i, (lane, head, direction, speed, length) in enumerate(entries):
        if representation == "prose":
            fact = (f"Car {i} is in lane {lane}, with displayed head at {head}, "
                    f"moving {direction} at speed {speed} and length {length}.")
        elif representation == "lanes":
            fact = f"{lane} | {i} | {head} | {direction} | {speed} | {length}"
        elif representation == "relations":
            fact = (f"Car {i}: lane offset from player {lane-y:+d}, head offset from "
                    f"player {head:+d}, direction={direction}, speed={speed}, length={length}")
        elif representation in ("ascii", "coordinates"):
            fact = (f"Car {i}: lane={lane}, head={head}, direction={direction}, "
                    f"speed={speed}, length={length}")
        else:
            raise ValueError(representation)
        facts.append(fact)
    if representation == "lanes":
        facts.sort(key=lambda row: (int(row.split("|")[0]), int(row.split("|")[1])))
        facts.insert(0, "lane | car ID | displayed head | direction | speed | length")
    if representation == "ascii":
        facts = [board["observation"]["state_string"], "Rows are lanes 9 down to 0.",
                 "Car metadata (head is the displayed head):", *facts]
    return "\n".join([heading, *facts])


def questions(board):
    entries = cars(board)
    if not entries:
        return {}
    spans = [_car_spans(car)["span_now"] for car in entries]
    cells = [[x for x in range(-48, 49, 12) if lo <= x <= hi] for lo, hi in spans]
    distances = [
        abs(car[0] - board["y"]) + min((abs(x) // 12 for x in footprint), default=float("inf"))
        for car, footprint in zip(entries, cells)
    ]
    lane, head, direction, speed, _ = entries[0]
    return {
        "occupancy": (f"Is x=0 in lane {lane} occupied by any car? Answer boolean.",
                      any(car[0] == lane and 0 in footprint for car, footprint in zip(entries, cells))),
        "nearest": ("Which car is nearest by Manhattan distance in cells to the player? "
                    "Use any on-board occupied cell, break ties by lower ID, and answer -1 if none.",
                    min(range(len(entries)), key=distances.__getitem__)
                    if min(distances) != float("inf") else -1),
        "count": ("How many cars have an on-board occupied cell within Manhattan distance 2 "
                  "cells of the player?", sum(d <= 2 for d in distances)),
        "motion": ("What is car 0's speed with + for right and - for left? Answer an integer.",
                   speed if direction == "right" else -speed),
        "position": ("What is car 0's displayed head position? Answer an integer.", head),
    }


def prompt(board, representation, kind, question):
    return (f"Reading question ({kind}).\n{render(board, representation)}\n"
            "Head values for speed <=12 encode phase. For occupancy recover the physical "
            "head by rounding toward the previous multiple of 12 in the direction of travel "
            "(floor head/12 for right, ceil for left), then extend the inclusive body opposite "
            "the direction by length. For faster cars use the displayed head directly. "
            "On-board cells have x in [-48,48] at multiples of 12.\n"
            f"{question}\nReply with JSON {{\"answer\": ...}}.")


def tasks(board, setup, example=None):
    formats = tuple(dict.fromkeys((*DEFAULT_FORMATS, setup.board_format)))
    for fmt in formats:
        for kind, (question, truth) in questions(board).items():
            task = prompt(board, fmt, kind, question)
            query = f"{example}\n\nNow solve this new board.\n{task}" if (
                example and setup.targeted_example == kind) else task
            yield fmt, kind, truth, task, query


def run(boards, model_client, setup, example=None):
    formats = tuple(dict.fromkeys((*DEFAULT_FORMATS, setup.board_format)))
    counts = {fmt: dict.fromkeys(KINDS, 0) for fmt in formats}
    failures, generation = [], []
    board_scores = {}
    usage = calls = generated = 0
    complete = getattr(model_client, "complete_reading", None)
    jobs = [(board, task) for board in boards for task in tasks(board, setup, example)]

    def ask(job):
        query = job[1][-1]
        return complete(query) if complete else model_client.complete(query, thinking=False)

    parallel = getattr(model_client, "parallel", map)
    active_hits = {}
    for (board, (fmt, kind, truth, task, _query)), response in zip(jobs, parallel(ask, jobs)):
        usage += response.tokens
        metrics = getattr(response, "metrics", None)
        calls += metrics["calls"] if metrics else 1
        generated += metrics.get("uncached_tokens", response.tokens) if metrics else response.tokens
        if metrics:
            generation.append(dict(metrics, id=board["id"], format=fmt, question=kind))
        try:
            answer = json.loads(response.text)["answer"]
        except (ValueError, TypeError, KeyError):
            answer = None
        # Require both the JSON value and its type: Python considers True == 1.
        correct = type(answer) is type(truth) and answer == truth
        counts[fmt][kind] += correct
        if fmt == setup.board_format:
            active_hits[board["id"]] = active_hits.get(board["id"], 0) + correct
            if not correct and board["split"] == "val":
                failures.append(dict(id=board["id"], split="val", category=kind,
                                     format=fmt, prompt=task, expected=truth, actual=answer))
    board_scores = {key: hits / len(KINDS) for key, hits in active_hits.items()}
    total = len(board_scores)
    by_format = {fmt: sum(values.values()) / (total * len(KINDS)) if total else None
                 for fmt, values in counts.items()}
    by_type = {kind: counts[setup.board_format][kind] / total if total else None for kind in KINDS}
    return dict(score=by_format[setup.board_format], subcategories=by_type,
                by_format=by_format, by_question_type=by_type,
                by_format_and_type={fmt: {kind: n / total if total else None for kind, n in group.items()}
                                    for fmt, group in counts.items()},
                examples=failures, boards=total, completion_tokens=usage, calls=calls, uncached_tokens=generated,
                board_scores=board_scores, generation=generation)

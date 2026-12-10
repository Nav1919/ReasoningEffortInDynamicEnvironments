# Measure collision forecasting from the visible board. Grade parsed worksheets
# against derived truth and report accuracy for fast, slow, and wrapping cars.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Collect and grade Freeway worksheets. Import run(boards, model_client, setup).
Inputs: snapshots, setup, model client and optional training example.
Outputs: overall worksheet span score and per-car-type span accuracy.
"""
from collections import Counter
from statistics import mean

from age_study.worksheet import grade, parse, prompts
from age_study.worksheet.answer_key import _car_spans, true_worksheet

from .reading import cars, render

CATEGORIES = ("fast", "slow", "wrapping")
PROCEDURE = ("Before writing the final block, check destination lanes, recover each physical "
             "head and phase, apply delayed wrapping before normal motion, check both span "
             "endpoints, then check x=0 and select the preferred move.")


def car_type(car):
    lo, hi = _car_spans(car)["span_now"]
    head = hi if car[2] == "right" else lo
    return "wrapping" if abs(head) > 48 else ("fast" if car[3] > 12 else "slow")


def worksheet_prompt(board, setup, thinking, example):
    rules = prompts.INSTRUCTIONS.read_text(encoding="utf-8").strip()
    _, separator, instructions = prompts.build_prompt(
        board["observation"], "thinking" if thinking else "worksheet"
    ).partition(rules)
    if not separator:
        raise ValueError("Worksheet instructions missing from upstream prompt")
    # The actor preamble embeds a second board. Supply one representation instead.
    parts = [render(board, setup.board_format), rules]
    if setup.worksheet_procedure:
        parts.append(PROCEDURE)
    if example:
        parts.append(example + "\nAnswer for the board at the top.")
    return "\n\n".join(parts) + instructions


def collect(boards, model_client, setup, example=None, *, thinking=True):
    complete = getattr(model_client, "complete_worksheet", model_client.complete)
    def ask(board):
        query = worksheet_prompt(board, setup, thinking, example)
        return complete(query, thinking=thinking)

    boards = list(boards)
    parallel = getattr(model_client, "parallel", map)
    for board, reply in zip(boards, parallel(ask, boards)):
        observation = board["observation"]
        parsed = parse.parse_worksheet(reply.text)
        parsed["generation"] = getattr(reply, "metrics", None) or dict(
            thinking_tokens=None, worksheet_tokens=None, total_tokens=reply.tokens,
            cap_hit=False, retried=False, format_ok=parsed["format_ok"], calls=1,
            category="valid" if parsed["format_ok"] else "malformed")
        truth = true_worksheet(observation)
        yield board, parsed, truth, grade.grade_worksheet(parsed, truth), reply.tokens


def _signature(span):
    return tuple(span["span_now"]), tuple(span["span_next"])


def score(rows):
    scores = {}
    generation = {}
    checks = {kind: [] for kind in CATEGORIES}
    examples = []
    for board, parsed, truth, grades, _ in rows:
        scores[board["id"]] = grades["span_accuracy"]
        generation[board["id"]] = parsed["generation"]
        if not parsed["format_ok"] and board["split"] == "val":
            examples.append(dict(id=board["id"], split="val", category="malformed",
                                 errors=parsed["errors"], actual=parsed["lines"]))
        if grades["span_accuracy"] < 1 and board["split"] == "val":
            examples.append(dict(id=board["id"], split="val", category="worksheet",
                                 expected=truth, actual=parsed["lines"]))
        for move, target in truth.items():
            lines = [line for line in parsed["lines"] if line["move"] == move]
            # Counters prevent a repeated span from satisfying multiple cars.
            predicted = Counter(_signature(car) for car in lines[0]["cars"]) if (
                len(lines) == 1 and lines[0]["lane"] == target["lane"]) else Counter()
            relevant = [car for car in cars(board) if car[0] == target["lane"] != 9]
            for car, span in zip(relevant, target["cars"]):
                category = car_type(car)
                signature = _signature(span)
                correct = predicted[signature] > 0
                predicted[signature] -= correct
                checks[category].append(correct)
                if not correct and board["split"] == "val":
                    examples.append(dict(id=board["id"], split="val", category=category,
                                         move=move, car=car, expected=span, actual=lines))
    return dict(score=mean(scores.values()) if scores else None, board_scores=scores,
                generation=generation,
                format_counts=dict(Counter(row["category"] for row in generation.values())),
                subcategories={kind: mean(values) if values else None for kind, values in checks.items()},
                counts={kind: len(values) for kind, values in checks.items()}, examples=examples)


def run(boards, model_client, setup, example=None):
    return score(collect(boards, model_client, setup, example))

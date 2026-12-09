# Extract action lines and the final selected move so worksheets remain diagnosable even when
# partially malformed.
# Import parse_worksheet(text). Only visible reply text is required. Parsed records include a
# format flag and diagnostics.
# Tests: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Parse worksheet replies. Import parse_worksheet(text).
Input: visible reply text. Output: parsed move lines, answer, format flag and
diagnostics. Malformed replies return partial results.
"""

import re


_MOVE = re.compile(r"([USD])\s*->\s*lane\s*([0-9])\s*:\s*(.*?)\s*=>\s*(SAFE|UNSAFE)", re.I)
_ANSWER = re.compile(r"answer\s*:\s*([USD])", re.I)
_NUMBER = r"[+-]?[0-9]{1,10}"
_SPAN = rf"(\[|\()\s*({_NUMBER})\s*,\s*({_NUMBER})\s*(\]|\))"
_CAR = re.compile(rf"car\s*(?:[0-9]+)?\s*:\s*{_SPAN}\s*->\s*{_SPAN}"
                  r"\s*,\s*covers\s*0\s*\?\s*(yes|no)", re.I)
_EMPTY = re.compile(r"no\s+cars", re.I)


def _parse_car(text):
    match = _CAR.fullmatch(text.strip())
    if not match:
        return None
    first, a, b, end_first, second, c, d, end_second, covers = match.groups()
    if (first, end_first) not in (("[", "]"), ("(", ")")) or (
            second, end_second) not in (("[", "]"), ("(", ")")):
        return None
    return {
        "span_now": [int(a), int(b)],
        "span_next": [int(c), int(d)],
        "covers_zero": covers.lower() == "yes",
    }


def parse_worksheet(text):
    lines, errors = [], []
    result = {"lines": lines, "answer": None, "format_ok": False, "errors": errors}
    if not isinstance(text, str):
        errors.append("Expected text.")
        return result

    order = []
    for number, raw in enumerate(str.splitlines(text), 1):
        line = raw.strip()
        if not line:
            continue
        answer = _ANSWER.fullmatch(line)
        if answer:
            order.append("Answer")
            if result["answer"] is None:
                result["answer"] = answer[1].upper()
            continue
        move = _MOVE.fullmatch(line)
        if not move:
            errors.append(f"Line {number}: expected a move or Answer: U/S/D.")
            continue
        action, lane, details, safety = move.groups()
        action = action.upper()
        order.append(action)
        cars = [] if _EMPTY.fullmatch(details) else [_parse_car(car) for car in details.split(";")]
        if None in cars:
            errors.append(f"Line {number}: invalid car entry for {action}.")
            continue
        lines.append({"move": action, "lane": int(lane), "cars": cars, "safety": safety.upper()})

    if order != ["U", "S", "D", "Answer"]:
        errors.append("Expected exactly U, S, D, Answer in that order.")
    result["format_ok"] = not errors
    return result

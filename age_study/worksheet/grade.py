# Score worksheet format, hazard predictions, and move-choice agreement separately against
# observed ground truth.
# Import grade_worksheet(parsed, truth). The parser and an answer key provide the inputs, and the
# output is a dictionary of metrics.
# Tests: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Grade a parsed worksheet. Import grade_worksheet(parsed, truth).
Inputs: parse_worksheet and true_worksheet results. Output: format, per-move
span and safety accuracy, and answer agreement with both preference rules.
"""

from collections import Counter


MOVES = "USD"


def preferred_move(safety):
    if any(safety.get(move) not in ("SAFE", "UNSAFE") for move in MOVES):
        return None
    return next((move for move in MOVES if safety[move] == "SAFE"), "D")


def _spans(cars):
    return Counter((tuple(car["span_now"]), tuple(car["span_next"])) for car in cars)


def grade_worksheet(parsed, truth):
    """Score each move equally. Missing or duplicate moves earn zero."""
    counts = Counter(line["move"] for line in parsed["lines"])
    lines = {line["move"]: line for line in parsed["lines"] if counts[line["move"]] == 1}
    own = {move: line["safety"] for move, line in lines.items()}
    labels = {move: truth[move]["safety"] for move in MOVES}
    span_matches = sum(
        move in lines and lines[move]["lane"] == truth[move]["lane"]
        and _spans(lines[move]["cars"]) == _spans(truth[move]["cars"])
        for move in MOVES
    )
    answer = parsed["answer"]
    return {
        "format_ok": parsed["format_ok"],
        "span_accuracy": span_matches / len(MOVES),
        "safety_accuracy": sum(own.get(move) == labels[move] for move in MOVES) / len(MOVES),
        "answer_follows_own_lines": answer is not None and answer == preferred_move(own),
        "answer_matches_truth_rule": answer is not None and answer == preferred_move(labels),
    }

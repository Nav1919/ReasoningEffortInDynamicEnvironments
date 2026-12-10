# Separate worksheet safety accuracy, adherence to the answer's own labels,
# and the action's actual safety in the replayed environment.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Score safety calls, adherence and simulator safety. Import run(...).
Inputs: snapshots, model client and setup or shared worksheet rows via score.
Outputs: decision stage score and component frequencies.
"""
from statistics import mean

from age_study import common
from age_study.worksheet.grade import preferred_move

from .forecast import collect


def action(parsed, setup):
    answer = parsed["answer"]
    if not setup.binding:
        return answer
    # Binding derives the action from the model's stated labels, even if its
    # free-form answer selected a different move.
    labels = {line["move"]: line["safety"] for line in parsed["lines"]}
    return preferred_move(labels) if len(parsed["lines"]) == 3 else None


def score(rows, setup, env_factory=common.make_env):
    components = {key: [] for key in ("safety_accuracy", "follows_own_lines", "safe_move")}
    examples = []
    board_scores = {}
    for board, parsed, truth, grades, _ in rows:
        env, _ = env_factory(board["difficulty"], board["seed"], board["prefix"])
        move = action(parsed, setup)
        values = (grades["safety_accuracy"], grades["answer_follows_own_lines"],
                  move is not None and not common.step_outcome(env, move)[1])
        board_scores[board["id"]] = int(values[-1])
        for category, value in zip(components, values):
            components[category].append(value)
            if value < 1 and board["split"] == "val":
                examples.append(dict(id=board["id"], split="val", category=category,
                                     raw_answer=parsed["answer"], executed=move,
                                     lines=parsed["lines"], truth=truth))
    scores = {key: mean(values) if values else None for key, values in components.items()}
    return dict(score=scores["safe_move"], subcategories=scores, examples=examples, board_scores=board_scores)


def run(boards, model_client, setup, example=None, env_factory=common.make_env):
    return score(collect(boards, model_client, setup, example), setup, env_factory)

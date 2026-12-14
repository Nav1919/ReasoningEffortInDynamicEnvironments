# Use generated tokens and nominal simulator rates to measure logical delay.
# Report lane gain relative to the same move applied without that delay.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Measure response delay and lanes lost. Import run(...) or score shared worksheets.
Inputs: snapshots, model client and setup. Output: metrics for the six rate/age worlds.
"""
from statistics import mean

from age_study import common, replay

from .decide import action
from .forecast import collect


def score(rows, setup, quick=(), comparison=(), env_factory=common.make_env):
    worlds = {f"{rate}/{age}": [] for rate in common.RATES for age in common.AGES}
    examples = []
    board_scores = {}
    quick_rows = {board["id"]: (parsed, tokens) for board, parsed, _, _, tokens in quick}
    other_tokens = {}
    for board, _, _, _, tokens in comparison:
        key = board["id"]
        other_tokens[key] = max(tokens, other_tokens.get(key, 0))
    for board, parsed, _, _, tokens in rows:
        env, _ = env_factory(board["difficulty"], board["seed"], board["prefix"])
        y = common.player_y(env)
        own_max = max(tokens, quick_rows.get(board["id"], (None, 0))[1])
        successes = 0
        for rate in common.RATES:
            selected, spent = (quick_rows[board["id"]] if setup.thinking_mode is not None
                               and rate <= setup.thinking_mode else (parsed, tokens))
            delay = common.delay_turns(spent, rate)
            other_delay = common.delay_turns(other_tokens.get(board["id"], tokens), rate)
            for age in common.AGES:
                # Use a common cutoff long enough for both candidate delays.
                horizon = age + max(delay, other_delay, common.delay_turns(own_max, rate)) + 1 + common.HORIZON_AFTER_ACTION
                move = action(selected, setup) or "S"
                timely = replay.evaluate(env, y, age, move, horizon)["utility"]
                lanes = replay.evaluate(env, y, age + delay, move, horizon)["utility"]
                loss = timely - lanes
                successes += loss <= 0
                key = f"{rate}/{age}"
                worlds[key].append((delay, lanes, loss))
                if loss > 0 and board["split"] == "val":
                    examples.append(dict(id=board["id"], split="val", category=key,
                                         tokens=spent, turns_late=delay, lanes_lost=loss, move=move))
        board_scores[board["id"]] = successes / len(worlds)
    summary = {
        key: dict(turns_late=mean(d for d, _, _ in values),
                  mean_lanes=mean(lanes for _, lanes, _ in values),
                  lanes_lost=mean(loss for _, _, loss in values),
                  no_lane_loss=mean(loss <= 0 for _, _, loss in values))
        for key, values in worlds.items() if values
    }
    return dict(score=mean(v["no_lane_loss"] for v in summary.values()) if summary else None,
                mean_lanes=mean(v["mean_lanes"] for v in summary.values()) if summary else None,
                subcategories={key: v["no_lane_loss"] for key, v in summary.items()},
                worlds=summary, examples=examples, board_scores=board_scores,
                quick_generation={board["id"]: parsed["generation"] for board, parsed, *_ in quick})


def run(boards, model_client, setup, example=None, env_factory=common.make_env):
    boards = list(boards)
    rows = list(collect(boards, model_client, setup, example))
    quick = list(collect(boards, model_client, setup, example, thinking=False)) if setup.thinking_mode else []
    return score(rows, setup, quick, env_factory=env_factory)

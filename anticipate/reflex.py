# Choose the first predicted safe move as the non-model baseline and as a fallback while the
# planner thinks.
# Import reflex_move or reflex_path. Input is the structured observation and output is a move or
# forecast action sequence.
# Tests: anticipate/tests/test_reflex.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).
# Tests: anticipate/tests/test_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/69).

"""Choose the first safe Freeway move in U, S, D order.

Import reflex_move for a single turn or reflex_path for a forecast from a
structured observation. Run python -m unittest -v anticipate.tests.test_reflex.
"""

from anticipate.forecast import danger_map


_DELTAS = {"U": 1, "S": 0, "D": -1}


def _destination(y, move):
    return max(0, min(9, y + _DELTAS[move]))


def reflex_move(y, danger, j):
    """Return the first safe move at the zero-based traffic update j."""
    for move in _DELTAS:
        lane = _destination(y, move)
        if lane in (0, 9) or not danger[lane][j]:
            return move
    return None


def reflex_path(observation, K=10):
    """Return moves, heights, first unavoidable collision turn, and end reason."""
    y = observation["state"]["player_states"]
    moves, heights = [], [y]
    result = {"moves": moves, "heights": heights, "hazard_in": None, "ends": "horizon"}
    if y == 9:
        result["ends"] = "goal"
        return result

    # The player enters the destination lane before traffic advances, so move
    # j must clear that lane after the traffic update at index j.
    danger = danger_map(observation, K)
    for j in range(K):
        move = reflex_move(y, danger, j)
        if move is None:
            result.update(hazard_in=j + 1, ends="hazard")
            break
        y = _destination(y, move)
        moves.append(move)
        heights.append(y)
        if y == 9:
            result["ends"] = "goal"
            break
    return result

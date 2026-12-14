# Compute collision labels and car spans for every move from the visible state rather than a live
# environment handle.
# Import true_worksheet(observation). See the simulator assumptions below for turn order,
# wrapping, and lane coordinates.
# Tests: age_study/worksheet/tests/test_answer_key.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65).

"""Build Freeway collision worksheets using only a saved observation.

Import and call true_worksheet(observation). Input: a Freeway observation
dict. Output: U, S, D entries with target lanes, car spans in observation
units, and safety labels.

Installed realtimegym/environments/freeway.py rules:
* Lines 111–120 move the player first, clamp, and return before updating
  traffic on reaching the goal. Line 192 reverses the simulator's lane axis.
* Lines 123–140 skip inactive cars, wrap heads already off the board to the
  opposite edge without moving or ticking their timer, and otherwise move
  one column when the timer expires or several columns for a fast car.
* Lines 141–154 check the updated footprint in the destination lane at
  simulator column 4, resetting on collision. Body offsets never wrap.
* Lines 191–211 encode columns at 12 units each, centered on column 4,
  fold timer phase into the displayed head, and encode inclusive lengths.
"""

_MOVE_DELTAS = {"U": 1, "S": 0, "D": -1}
_COLUMN = 12
_EDGE = 4 * _COLUMN


def _car_spans(car):
    _, encoded_head, direction, speed, length = car
    sign = 1 if direction == "right" else -1
    # Slow cars have one discrete head column plus a heading-relative timer phase.
    if speed <= _COLUMN:
        column, phase = divmod(sign * encoded_head, _COLUMN)
        head = sign * column * _COLUMN
        displacement = _COLUMN if phase + speed == _COLUMN else 0
    else:
        head = encoded_head
        displacement = speed

    if head < -_EDGE:
        next_head = _EDGE
    elif head > _EDGE:
        next_head = -_EDGE
    else:
        next_head = head + sign * displacement

    next_span = sorted((next_head, next_head - sign * length))
    return {
        "span_now": sorted((head, head - sign * length)),
        "span_next": next_span,
        "covers_zero": next_span[0] <= 0 <= next_span[1],
    }


def true_worksheet(observation: dict) -> dict:
    """Return move entries with lane, cars in input order, and safety."""
    state = observation["state"]
    worksheet = {}
    for move, delta in _MOVE_DELTAS.items():
        lane = max(0, min(9, state["player_states"] + delta))
        cars = [
            _car_spans(car)
            for car in state["car_states"]
            if lane != 9 and car[0] == lane and car[1] is not None
        ]
        worksheet[move] = {
            "lane": lane,
            "cars": cars,
            "safety": "UNSAFE" if any(car["covers_zero"] for car in cars) else "SAFE",
        }
    return worksheet

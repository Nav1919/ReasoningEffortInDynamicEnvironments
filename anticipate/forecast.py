# Project traffic forward from visible car rows so the anticipatory policy can inspect planned
# arrival states.
# Import danger_map or future_cars. Car coordinates and phase use Freeway observation units.
# Tests: anticipate/tests/test_forecast.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).

"""Forecast Freeway cars and blocked lanes from a structured observation.

Import step_cars, car_span, future_cars, or danger_map from this module.
The forecasts describe consecutive traffic updates, with car rows in the
observation's encoding and lane occupancy at x=0. Run the tests with
python -m unittest -v anticipate.tests.test_forecast.
"""

_COLUMN = 12
_EDGE = 4 * _COLUMN


def _decode_head(displayed_head, sign, speed):
    # freeway.py:199–206 encodes timer phase in the direction of travel.
    if speed <= _COLUMN:
        column, phase = divmod(sign * displayed_head, _COLUMN)
        return sign * column * _COLUMN, phase
    return displayed_head, 0


def step_cars(car_states):
    """Return the next traffic update, preserving observation row order."""
    next_cars = []
    for lane, displayed_head, direction, speed, length in car_states:
        if displayed_head is None:  # freeway.py:123–125, 196–198
            next_cars.append([lane, displayed_head, direction, speed, length])
            continue

        sign = 1 if direction == "right" else -1  # freeway.py:199
        head, phase = _decode_head(displayed_head, sign, speed)
        # freeway.py:127–133 wraps the existing real head without ticking.
        if head < -_EDGE:
            head = _EDGE
        elif head > _EDGE:
            head = -_EDGE
        elif speed > _COLUMN:
            head += sign * speed  # freeway.py:139–140, 199–201
        else:
            # freeway.py:134–138 resets the timer to period - 1 on movement.
            phase += speed
            if phase == _COLUMN:
                head += sign * _COLUMN
                phase = 0

        # freeway.py:201–206 folds the updated phase back into the display.
        next_cars.append([lane, head + sign * phase, direction, speed, length])
    return next_cars


def car_span(car):
    """Return the physical head-to-tail span, or None for an inactive car."""
    _, displayed_head, direction, speed, length = car
    if displayed_head is None:  # freeway.py:124–125, 196–198
        return None
    sign = 1 if direction == "right" else -1
    head, _ = _decode_head(displayed_head, sign, speed)
    # freeway.py:126, 142–143, 210 extends the body without wrapping it.
    return sorted((head, head - sign * length))


def future_cars(observation, K=10):
    """Return K traffic states starting one update after the observation."""
    cars = observation["state"]["car_states"]
    future = []
    for _ in range(K):
        cars = step_cars(cars)
        future.append(cars)
    return future


def danger_map(observation, K=10):
    """Return K booleans per lane (1–8), starting after one traffic update."""
    blocked = {lane: [False] * K for lane in range(1, 9)}
    for index, cars in enumerate(future_cars(observation, K)):
        for car in cars:
            span = car_span(car)
            if span is not None and span[0] <= 0 <= span[1]:  # freeway.py:142–143
                blocked[car[0]][index] = True
    return blocked

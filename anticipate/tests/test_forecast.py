# Check traffic phase, wrapping, occupancy, and agreement between the pure model and the
# simulator.
# Run python -m unittest -v anticipate.tests.test_forecast. Uses hand-built car rows and 20 saved
# starts replayed in Freeway.
# Covers anticipate/forecast.py, anticipate/check_forecast.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67.

"""Exercise Freeway forecasts with hand-made cars and 20 saved starts.

Run python -m unittest -v anticipate.tests.test_forecast from the repository
root. The integration check uses the same replay checker as the full audit.
"""

import unittest

from anticipate.check_forecast import check_forecast, load_snapshots
from anticipate.forecast import car_span, danger_map, future_cars, step_cars


class ForecastTests(unittest.TestCase):
    def test_speed_four_right_full_cycle(self):
        car = [1, -12, "right", 4, 11]
        observation = {"state": {"car_states": [car]}}
        self.assertEqual(
            future_cars(observation, 3),
            [[[1, head, "right", 4, 11]] for head in (-8, -4, 0)],
        )
        self.assertEqual(car_span([1, -4, "right", 4, 11]), [-23, -12])
        blocked = danger_map(observation, 3)
        self.assertEqual(blocked, {1: [False, False, True], **{
            lane: [False] * 3 for lane in range(2, 9)
        }})
        self.assertEqual(car, [1, -12, "right", 4, 11])

    def test_speed_six_left(self):
        car = [2, 12, "left", 6, 11]
        phased = [2, 6, "left", 6, 11]
        self.assertEqual(step_cars([car]), [phased])
        self.assertEqual(car_span(phased), [12, 23])
        self.assertEqual(step_cars([phased]), [[2, 0, "left", 6, 11]])

    def test_fast_car_and_unwrapped_body(self):
        car = [3, 36, "right", 48, 47]
        crossed = [3, 84, "right", 48, 47]
        self.assertEqual(step_cars([car]), [crossed])
        self.assertEqual(car_span(crossed), [37, 84])
        wrapped = [3, -48, "right", 48, 47]
        self.assertEqual(step_cars([crossed]), [wrapped])
        self.assertEqual(car_span(wrapped), [-95, -48])

    def test_wrap_at_each_edge_preserves_phase(self):
        cars = [[4, -66, "left", 6, 11], [5, 68, "right", 4, 11]]
        self.assertEqual(step_cars(cars), [[4, 42, "left", 6, 11], [5, -40, "right", 4, 11]])
        # This display is past the edge, but the real head is still on it.
        self.assertEqual(step_cars([[5, 56, "right", 4, 11]]), [[5, 60, "right", 4, 11]])

    def test_inactive_car(self):
        car = [8, None, None, None, None]
        self.assertEqual(step_cars([car]), [car])
        self.assertIsNone(car_span(car))
        self.assertEqual(danger_map({"state": {"car_states": [car]}}, 1)[8], [False])

    def test_checker_on_twenty_snapshots(self):
        results = check_forecast(load_snapshots()[:20])
        self.assertEqual((results.states, results.pairs, results.worksheet_moves), (20, 155, 60))
        self.assertTrue(results.passed, results.mismatches)
        self.assertEqual(results.exact_worksheet, 60)
        self.assertEqual(results.reached_horizon, 14)
        self.assertEqual(results.skipped_pairs, {
            "goal before traffic update": 18,
            "no safe move": 27,
        })
        self.assertEqual(results.stops[3, "no safe move"], 2)


if __name__ == "__main__":
    unittest.main()

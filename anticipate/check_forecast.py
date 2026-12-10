# Compare the pure traffic forecast with the simulator that produced the snapshot bank.
# Run python -m anticipate.check_forecast. Reads seeded action prefixes and reports exact state
# and occupancy agreement without inference.
# Tests: anticipate/tests/test_forecast.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).

"""Compare observation-only forecasts with the pinned Freeway simulator.

Run python -m anticipate.check_forecast from the repository root. The snapshot
JSONL supplies the ordered difficulty/seed/prefix manifest. The checker prints
exact state and lane-map counts, skipped pairs, and the first ten discrepancies.
The snapshot integration test is in anticipate/tests/test_forecast.py.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from age_study.common import make_env, plain, step_outcome
from age_study.worksheet.answer_key import true_worksheet
from anticipate.forecast import car_span, danger_map, future_cars

SNAPSHOTS = Path(__file__).resolve().parents[1] / "age_study/data/snapshots.jsonl"
HORIZON = 10


@dataclass
class Results:
    states: int = 0
    pairs: int = 0
    exact_cars: int = 0
    exact_danger: int = 0
    worksheet_moves: int = 0
    exact_worksheet: int = 0
    reached_horizon: int = 0
    skipped_pairs: Counter = field(default_factory=Counter)
    stops: Counter = field(default_factory=Counter)
    mismatches: list[str] = field(default_factory=list)

    def record(self, snapshot_id, k, lane, kind, forecast, actual):
        if forecast != actual and len(self.mismatches) < 10:
            self.mismatches.append(
                f"{snapshot_id} k={k} lane={lane} {kind} forecast={forecast!r} true={actual!r}"
            )

    def stop(self, k, reason, *, compared=False):
        self.stops[k, reason] += 1
        self.skipped_pairs[reason] += HORIZON - k + (not compared)

    @property
    def passed(self):
        return self.exact_cars == self.exact_danger == self.pairs


def _first_safe_step(env):
    for action in "SUD":
        trial, collided, goal, done = step_outcome(env, action)
        if not collided:
            return trial, goal, done
    return None


def load_snapshots():
    with SNAPSHOTS.open() as source:
        return [json.loads(line) for line in source]


def _blocked_after_step(env):
    # Evaluate the simulator's discrete footprint directly (freeway.py:126,
    # 142–143, 210), independently of the forecast's displayed-head decoding.
    return {
        9 - lane
        for head, lane, _, speed, length in env.cars
        if speed is not None and 0 <= (head - 4) * (1 if speed > 0 else -1) < length
    }


def check_forecast(snapshots):
    """Check each recorded start without modifying the snapshot or simulator."""
    results = Results()
    for snapshot in snapshots:
        snapshot_id = snapshot["id"]
        observation = snapshot["observation"]
        env, _ = make_env(snapshot["difficulty"], snapshot["seed"], snapshot["prefix"])
        predicted_cars = future_cars(observation, HORIZON)
        predicted_danger = danger_map(observation, HORIZON)
        results.states += 1

        # The worksheet describes the traffic update before any player reset.
        for move, entry in true_worksheet(observation).items():
            lane = entry["lane"]
            expected = [car["span_next"] for car in entry["cars"]]
            spans = [
                car_span(car) for car in predicted_cars[0]
                if car[0] == lane and car[1] is not None
            ]
            results.worksheet_moves += 1
            results.exact_worksheet += spans == expected
            results.record(snapshot_id, 1, lane, f"worksheet {move}", spans, expected)

        # Each candidate is tried on a copy by step_outcome, so a collision
        # cannot affect the accepted trajectory. A goal ends the episode before
        # traffic moves, while a timeout is checked after the traffic update.
        for k, cars in enumerate(predicted_cars, 1):
            outcome = _first_safe_step(env)
            if outcome is None:
                results.stop(k, "no safe move")
                break
            env, goal, done = outcome
            if goal:
                results.stop(k, "goal before traffic update")
                break
            actual_cars = plain(env.observe())["state"]["car_states"]
            actual_blocked = _blocked_after_step(env)
            blocked = {lane for lane, turns in predicted_danger.items() if turns[k - 1]}
            results.pairs += 1
            results.exact_cars += cars == actual_cars
            results.exact_danger += blocked == actual_blocked
            if cars != actual_cars or blocked != actual_blocked:
                _record_step_mismatches(
                    results, snapshot_id, k, cars, actual_cars,
                    blocked, actual_blocked,
                )
            if k == HORIZON:
                results.reached_horizon += 1
            if done and k < HORIZON:
                results.stop(k, "timeout after traffic update", compared=True)
                break
    return results


def _record_step_mismatches(results, snapshot_id, k, cars, actual, blocked, actual_blocked):
    for lane in sorted({car[0] for car in cars + actual} | blocked | actual_blocked):
        results.record(
            snapshot_id, k, lane, "cars",
            [car for car in cars if car[0] == lane],
            [car for car in actual if car[0] == lane],
        )
        results.record(
            snapshot_id, k, lane, "danger", lane in blocked, lane in actual_blocked,
        )


def main():
    results = check_forecast(load_snapshots())
    print(f"States checked: {results.states}")
    print(f"(state, k) pairs checked: {results.pairs}/{results.states * HORIZON}")
    print(f"Exact car_state matches: {results.exact_cars}/{results.pairs}")
    print(f"Danger_map matches: {results.exact_danger}/{results.pairs}")
    print(f"k=1 worksheet move spans: {results.exact_worksheet}/{results.worksheet_moves}")
    print(f"(state, k) pairs skipped: {sum(results.skipped_pairs.values())}")
    for reason, count in sorted(results.skipped_pairs.items()):
        print(f"  {reason}: {count}")
    print(f"Rollouts that reached k={HORIZON}: {results.reached_horizon}/{results.states}")
    print("Early rollout stops by k and reason:")
    if not results.stops:
        print("  none")
    for (k, reason), count in sorted(results.stops.items()):
        print(f"  k={k}: {reason}: {count}")
    print("First 10 mismatches:" if results.mismatches else "Mismatches: none")
    for mismatch in results.mismatches:
        print(mismatch)
    print("PASS" if results.passed else "FAIL")
    return 0 if results.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

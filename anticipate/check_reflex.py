# Audit the observation-only reflex policy across simulator replays of saved starts and first
# hazards.
# Run python -m anticipate.check_reflex. Inputs are seeded snapshots and the pinned simulator, and
# output is the aggregate report.
# Related checks: anticipate/tests/test_reflex.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).
# Added regression coverage: anticipate/tests/test_reporting.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75).
# Remaining coverage: CLI mismatch exit status remains untested.

"""Check reflex plans on the saved Freeway snapshots using the simulator.

Run python -m anticipate.check_reflex from the repo root. Each saved seed and
prefix provides a start. The report checks heights, collision-free play, and
all three moves at forecast hazards. Unit tests are in tests/test_reflex.py
inside the anticipate package.
"""

from collections import Counter

from age_study.common import make_env, player_y, step_outcome
from anticipate.check_forecast import HORIZON, load_snapshots
from anticipate.reflex import reflex_path


def check_reflex(snapshots):
    """Return replay totals, forecast distributions, and first ten mismatches."""
    totals = Counter()
    hazards = Counter()
    ends = Counter()
    mismatches = []

    def record(snapshot_id, check, forecast, actual):
        if forecast != actual and len(mismatches) < 10:
            mismatches.append(f"{snapshot_id} {check}: forecast={forecast!r} true={actual!r}")

    for snapshot in snapshots:
        snapshot_id = snapshot["id"]
        path = reflex_path(snapshot["observation"], HORIZON)
        hazard = path["hazard_in"]
        hazards[hazard] += 1
        ends[path["ends"]] += 1
        totals["snapshots"] += 1
        totals["planned_moves"] += len(path["moves"])

        env, _ = make_env(snapshot["difficulty"], snapshot["seed"], snapshot["prefix"])
        heights = [player_y(env)]
        collision_at = None
        # step_outcome deep-copies its input. A collision invalidates the
        # returned height and any later moves. A win returns the player to the
        # shoulder (freeway.py:116–120), so the goal flag records passage of 9.
        for k, move in enumerate(path["moves"], 1):
            env, collided, goal, done = step_outcome(env, move)
            totals["played_moves"] += 1
            if collided:
                collision_at = k
                break
            heights.append(9 if goal else player_y(env))
            if done:
                break

        expected = path["heights"]
        totals["height_matches"] += heights == expected
        completed_safely = collision_at is None and len(heights) == len(expected)
        totals["safe_prefixes"] += completed_safely
        record(snapshot_id, "heights", expected, heights)
        if not completed_safely:
            outcome = f"collision at k={collision_at}" if collision_at else "early termination"
            record(snapshot_id, "safe prefix", "all planned moves safe", outcome)

        if hazard is not None:
            # Probe each action from the same last safe state, discarding all
            # resulting environments so a trial reset cannot affect another.
            if completed_safely and not env.terminal:
                collisions = {move: step_outcome(env, move)[1] for move in "USD"}
                totals["hazard_probes"] += len(collisions)
                totals["all_moves_collide"] += all(collisions.values())
            else:
                collisions = "hazard state not reached"
            record(snapshot_id, f"hazard at k={hazard}", dict.fromkeys("USD", True), collisions)

    return totals, hazards, ends, mismatches


def main():
    totals, hazards, ends, mismatches = check_reflex(load_snapshots())
    count = totals["snapshots"]
    hazard_count = count - hazards[None]
    print(f"Snapshots checked: {count}")
    print(f"Reflex moves replayed: {totals['played_moves']}/{totals['planned_moves']}")
    print(f"Exact height sequences: {totals['height_matches']}/{count}")
    print(f"Collision-free planned prefixes: {totals['safe_prefixes']}/{count}")
    print(f"All three moves collide at the hazard: {totals['all_moves_collide']}/{hazard_count}")
    print(f"Hazard moves probed: {totals['hazard_probes']}/{3 * hazard_count}")
    print("hazard_in distribution:")
    for hazard in (None, *range(1, HORIZON + 1)):
        print(f"  {hazard}: {hazards[hazard]}")
    print("ends counts:")
    for reason in ("goal", "hazard", "horizon"):
        print(f"  {reason}: {ends[reason]}")
    print("First 10 mismatches:" if mismatches else "Mismatches: none")
    for mismatch in mismatches:
        print(mismatch)
    passed = (
        count == 478
        and totals["height_matches"] == totals["safe_prefixes"] == count
        and totals["all_moves_collide"] == hazard_count
    )
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

# Plot traffic and reflex projections for two saved training boards to illustrate the forecasting
# model.
# Run python -m anticipate.visualize. Reads saved snapshots and uses Matplotlib to produce PNG
# figures.
# Related checks: anticipate/tests/test_forecast.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).
# Related checks: anticipate/tests/test_reflex.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/67).
# Added regression coverage: anticipate/tests/test_reporting.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75).
# Remaining coverage: Missing-snapshot behavior remains untested.

"""Print and plot traffic and reflex paths for two saved training snapshots.

Run python -m anticipate.visualize using the existing Matplotlib environment.
The command reads saved observations and writes PNGs to anticipate/figures.
The plotted forecasts and policy are covered by tests/test_forecast.py and
tests/test_reflex.py inside the anticipate package.
"""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from anticipate.check_forecast import HORIZON, load_snapshots
from anticipate.forecast import car_span, danger_map, future_cars
from anticipate.reflex import reflex_path


FIGURES = Path(__file__).resolve().parent / "figures"
TURNS = ["now", *(f"+{k}" for k in range(1, HORIZON + 1))]


def _traffic_and_path(observation):
    # The current occupancy comes straight from the observed spans. The first
    # forecast update is the second grid column, since column zero is "now".
    current = set()
    for car in observation["state"]["car_states"]:
        span = car_span(car)
        if span is not None and span[0] <= 0 <= span[1]:
            current.add(car[0])
    danger = danger_map(observation, HORIZON)
    traffic = [
        [lane in current, *danger.get(lane, [False] * HORIZON)]
        for lane in range(10)
    ]
    return traffic, reflex_path(observation, HORIZON)


def _print_grid(snapshot_id, traffic, path):
    cells = [["#" if blocked else "." for blocked in row] for row in traffic]
    heights = path["heights"]
    for k, lane in enumerate(heights):
        cells[lane][k] = "G" if lane == 9 else "P"
    if path["hazard_in"] is not None:
        cells[heights[-1]][path["hazard_in"]] = "X"

    print(snapshot_id)
    print("Lane " + "".join(f"{turn:>4}" for turn in TURNS))
    for lane in range(9, -1, -1):
        print(f"{lane:>4} " + "".join(f"{cell:>4}" for cell in cells[lane]))
    print("Legend  # blocked  . free  P player  X hazard  G goal")


def _save_plot(snapshot_id, traffic, path):
    figure = Figure(figsize=(8.4, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.imshow(traffic, origin="lower", cmap=ListedColormap(["#f4f6f8", "#374151"]),
              vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(TURNS)), TURNS)
    ax.set_yticks(range(10))
    ax.set_xticks([k - 0.5 for k in range(len(TURNS) + 1)], minor=True)
    ax.set_yticks([lane - 0.5 for lane in range(11)], minor=True)
    ax.grid(which="minor", color="#c5ccd5", linewidth=0.65)
    ax.tick_params(which="minor", length=0)
    ax.set(xlabel="Turns from now", ylabel="Lane", title=f"Freeway reflex · {snapshot_id}")

    heights = path["heights"]
    ax.plot(range(len(heights)), heights, "-o", color="#007291", linewidth=2,
            markersize=5, markeredgecolor="white", label="Reflex path")
    if path["hazard_in"] is not None:
        ax.plot(path["hazard_in"], heights[-1], marker="X", color="#c61c32",
                markersize=11, markeredgecolor="white", linestyle="none", label="Hazard")
    elif path["ends"] == "goal":
        ax.plot(len(heights) - 1, 9, marker="*", color="#007747", markersize=13,
                markeredgecolor="white", linestyle="none", label="Goal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False)
    figure.savefig(FIGURES / f"{snapshot_id}.png", dpi=160)


def _print_spans(observation, lane):
    print(f"Lane {lane} car spans in observation order (x units)")
    states = [observation["state"]["car_states"], *future_cars(observation, 3)]
    for k, cars in enumerate(states):
        spans = [car_span(car) for car in cars if car[0] == lane]
        print(f"  {TURNS[k]}: {spans}")


def main():
    # Choose the first training examples that show at least three safe moves
    # before a hazard, and a complete crossing within the display horizon.
    examples = {}
    for snapshot in load_snapshots():
        if snapshot["split"] != "train":
            continue
        traffic, path = _traffic_and_path(snapshot["observation"])
        if path["ends"] == "goal" or (path["hazard_in"] or 0) >= 4:
            examples.setdefault(path["ends"], (snapshot, traffic, path))
        if len(examples) == 2:
            break

    FIGURES.mkdir(exist_ok=True)
    for reason in ("hazard", "goal"):
        snapshot, traffic, path = examples[reason]
        _print_grid(snapshot["id"], traffic, path)
        _save_plot(snapshot["id"], traffic, path)
        if reason == "hazard":
            _print_spans(snapshot["observation"], path["heights"][-1])
        print()


if __name__ == "__main__":
    main()

"""Create offline PNG/SVG baseline figures from validated trajectory logs.

CLI: python -m train_efficient_reasoning.create_plots --log-dir RUN_DIR
     --output-dir FIGURE_DIR
Input: manifest.json and the trajectory JSON logs it names. Those logs are the
same objects written by run_single_experiment. This does not read summary.csv;
summary_rows rebuilds the table from the trajectories, so plot rows match that
CSV. Output: a three-panel figure of caller-scored reward, y_max, and collisions,
plus exact plotting data and coverage counts. Reward is 100 − t for completed
episodes only. Replays completed games and rejects mixed settings. Never calls
a model. Failed or pending jobs are gaps, not zero scores. Tests:
tests/test_baselines.py.
"""

import argparse
from pathlib import Path

from train_efficient_reasoning.run_baselines import summary_rows, validate_episode, validate_grid
from train_efficient_reasoning.run_single_experiment import read_json, write_json


def create_plots(log_dir, output_dir):
    directory, destination = Path(log_dir), Path(output_dir)
    manifest = read_json(directory / "manifest.json")
    validate_grid(manifest)
    for job in manifest["jobs"]:
        if job["status"] == "completed":
            validate_episode(read_json(directory / job["log_path"]), job, manifest)
    rows = summary_rows(directory, manifest)
    completed = [row for row in rows if row["status"] == "completed"]
    if not completed:
        raise ValueError("No completed trajectories to plot")
    destination.mkdir(parents=True, exist_ok=True)
    # Agg avoids opening another GUI or loading a model during figure creation.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pressures = sorted(manifest["cutoffs"])
    seeds = manifest["seeds"]
    lookup = {(r["seed"], r["time_pressure"]): r for r in completed}
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    metrics = (("reward", "Reward", "100 − t"),
               ("y_max", "Maximum height reached", "Maximum y (lanes)"),
               ("collisions", "Collisions per trajectory", "Collisions (count)"))
    for axis, (metric, title, label) in zip(axes, metrics):
        for seed in seeds:
            values = [lookup.get((seed, p), {}).get(metric, np.nan) for p in pressures]
            axis.plot(pressures, values, marker="o", linewidth=1, alpha=.65, label=f"Map {seed}")
        means = []
        for p in pressures:
            values = [r[metric] for r in completed if r["time_pressure"] == p]
            means.append(sum(values) / len(values) if values else np.nan)
        axis.plot(pressures, means, color="black", linewidth=2.5, label="Mean of completed maps")
        axis.set(xscale="log", title=title, xlabel="New reasoning words revealed per turn", ylabel=label)
        axis.set_xscale("log", base=2)
        axis.set_xticks(pressures, [str(p) for p in pressures], rotation=45)
        axis.grid(alpha=.2)
        if metric == "y_max":
            axis.set_ylim(-.2, 9.5)
    axes[0].legend(fontsize=8)
    counts = {p: sum(r["time_pressure"] == p for r in completed) for p in pressures}
    figure.suptitle("Frozen Qwen advisor + non-thinking actor — Freeway baselines\n"
                   "Reward = 100 − turns", fontsize=13)
    coverage = "; ".join(f"{p}: {counts[p]}/{len(seeds)}" for p in pressures)
    figure.supxlabel(f"Source: {directory.name}; {manifest['created_at']}\nCompleted maps per cutoff: {coverage}", fontsize=8)
    paths = []
    for extension in ("png", "svg"):
        path = destination / f"baseline_metrics.{extension}"
        figure.savefig(path, dpi=180)
        paths.append(path)
    plt.close(figure)
    write_json(destination / "plot_data.json", dict(
        source=str(directory), model_digests=manifest["model_digests"],
        prompt_hashes=manifest["config"]["prompt_hashes"], completed_by_cutoff=counts,
        completed=len(completed), planned=len(rows), rows=rows,
    ))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in create_plots(**vars(args)):
        print(path)


if __name__ == "__main__":
    main()

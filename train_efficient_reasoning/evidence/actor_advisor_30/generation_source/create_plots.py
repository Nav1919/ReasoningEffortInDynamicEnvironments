"""Create offline PNG/SVG figures from validated trajectory logs.

CLI: python -m train_efficient_reasoning.create_plots --log-dir RUN_DIR
     --output-dir FIGURE_DIR
Input: manifest.json and the trajectory JSON logs it names. Those logs are the
same objects written by run_single_experiment. This does not read summary.csv;
summary_rows rebuilds the table from the trajectories, so plot rows match that
CSV. Output: the three-panel baseline figure (caller-scored reward, y_max, and
collisions), a sweep of the candidate score
gamma*(100-t) + alpha*y_max - beta*n_collisions on those same completed logs,
plus exact plotting data and coverage counts. Baseline reward is 100 − t for
completed episodes only. The sweep plugs logged t, y_max, and collisions into
a fixed constant grid. It does not fit the constants. Replays completed games
and rejects mixed settings. Never calls a model. Failed or pending jobs are
gaps, not zero scores. Tests: tests/test_baselines.py.
"""

import argparse
from pathlib import Path

from train_efficient_reasoning.run_baselines import summary_rows, validate_episode, validate_grid
from train_efficient_reasoning.run_single_experiment import read_json, write_json


# Fixed grid for R = gamma*(100 - t) + alpha*y_max - beta*n_collisions.
# (1, 0, 0) is the baseline 100-t. (3, 1, 2) is the frozen actor prompt.
# Larger alpha and beta make one lane or one collision worth several
# remaining turns, so the figure shows when those terms compete with speed.
# These constants are not chosen from the logs.
GAMMAS = (0, 1, 3)
ALPHAS = (0, 1, 5, 10)
BETAS = (0, 2, 10)
BASELINE_WEIGHTS = (1, 0, 0)
PROMPT_WEIGHTS = (3, 1, 2)
FORMULA = "gamma*(100 - t) + alpha*y_max - beta*n_collisions"


def weight_grid():
    """Return (gamma, alpha, beta) in lexicographic order."""
    grid = [(g, a, b) for g in GAMMAS for a in ALPHAS for b in BETAS]
    missing = [w for w in (BASELINE_WEIGHTS, PROMPT_WEIGHTS) if w not in grid]
    if missing:
        raise ValueError(f"Formula grid dropped reference weights: {missing}")
    return grid


def formula_value(t, y_max, collisions, gamma, alpha, beta):
    """Score one logged episode. n_collisions is the logged collision count."""
    return gamma * (100 - t) + alpha * y_max - beta * collisions


def formula_sweep(completed):
    """Apply the fixed constant grid to completed logs only."""
    episodes = []
    for row in completed:
        scores = []
        for gamma, alpha, beta in weight_grid():
            speed = gamma * (100 - row["t"])
            height = alpha * row["y_max"]
            penalty = beta * row["collisions"]
            scores.append(dict(
                gamma=gamma, alpha=alpha, beta=beta,
                speed_term=speed, height_term=height, collision_term=-penalty,
                value=speed + height - penalty,
            ))
        episodes.append(dict(
            seed=row["seed"], time_pressure=row["time_pressure"],
            t=row["t"], y_max=row["y_max"], collisions=row["collisions"],
            scores=scores,
        ))
    return dict(
        expression=FORMULA,
        note=("Fixed grid applied to completed logs. Not fit to these runs. "
              "The total rises with gamma and alpha and falls with beta, so the "
              "largest cell is not a selected optimum. Compare term balance."),
        gammas=list(GAMMAS), alphas=list(ALPHAS), betas=list(BETAS),
        baseline_weights=list(BASELINE_WEIGHTS),
        prompt_weights=list(PROMPT_WEIGHTS),
        episodes=episodes,
    )


def _save(figure, destination, stem):
    paths = []
    for extension in ("png", "svg"):
        path = destination / f"{stem}.{extension}"
        figure.savefig(path, dpi=180)
        paths.append(path)
    return paths


def _weight_label(weights):
    return f"{weights[0]},{weights[1]},{weights[2]}"


def plot_baseline(completed, manifest, directory, destination):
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
    paths = _save(figure, destination, "baseline_metrics")
    plt.close(figure)
    return paths, counts


def plot_formula_sweep(sweep, directory, manifest, destination):
    """Show the candidate score and its three terms on every completed log."""
    import matplotlib.pyplot as plt
    import numpy as np

    episodes = sweep["episodes"]
    weights = weight_grid()
    n_episodes, n_weights = len(episodes), len(weights)
    values = np.array([[s["value"] for s in ep["scores"]] for ep in episodes], dtype=float)
    speed = np.array([[s["speed_term"] for s in ep["scores"]] for ep in episodes], dtype=float)
    height = np.array([[s["height_term"] for s in ep["scores"]] for ep in episodes], dtype=float)
    penalty = np.array([[s["collision_term"] for s in ep["scores"]] for ep in episodes], dtype=float)
    labels = [_weight_label(w) for w in weights]
    x = np.arange(n_weights)
    figure = plt.figure(
        figsize=(max(14, n_weights * 0.38 + 2.5), max(7.2, 3.2 + n_episodes * 0.32)),
        layout="constrained",
    )
    grid = figure.add_gridspec(2, 1, height_ratios=(1.05, 1.45))
    bars = figure.add_subplot(grid[0])
    heat = figure.add_subplot(grid[1])
    width = 0.26
    bars.bar(x - width, speed.mean(axis=0), width, label="γ(100−t)", color="#4C78A8")
    bars.bar(x, height.mean(axis=0), width, label="α y_max", color="#F58518")
    bars.bar(x + width, penalty.mean(axis=0), width, label="−β collisions", color="#E45756")
    bars.plot(x, values.mean(axis=0), color="black", marker="o", markersize=3,
              linewidth=1.2, label="Mean total", zorder=3)
    bars.axhline(0, color="black", linewidth=0.6)
    bars.set_ylabel("Mean over completed logs")
    bars.set_title("Term balance for R = γ(100−t) + α y_max − β n_collisions")
    bars.grid(axis="y", alpha=.2)
    figure.legend(*bars.get_legend_handles_labels(), fontsize=8, ncol=4,
                  loc="outside upper center", frameon=False)
    bars.set_xticks(x, labels, rotation=90, fontsize=7)
    bars.set_xlabel("γ, α, β")

    limit = max(abs(float(values.min())), abs(float(values.max())), 1.0)
    heat.imshow(values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    heat.set_xticks(x, labels, rotation=90, fontsize=7)
    heat.set_yticks(range(n_episodes), [
        (f"map {ep['seed']} · {ep['time_pressure']} words"
         f" · 100−t={100 - ep['t']} · y={ep['y_max']} · collisions={ep['collisions']}")
        for ep in episodes
    ], fontsize=7)
    heat.set_xlabel("γ, α, β")
    heat.set_title("γ(100−t) + α y_max − β collisions on each completed trajectory")
    figure.colorbar(heat.images[0], ax=heat, label="Candidate score")
    shades = {BASELINE_WEIGHTS: "#117A65", PROMPT_WEIGHTS: "#1B4F72"}
    for index, weights_i in enumerate(weights):
        if index and weights_i[0] != weights[index - 1][0]:
            for axis in (bars, heat):
                axis.axvline(index - 0.5, color="0.35", linewidth=0.7, linestyle="--")
        color = shades.get(weights_i)
        if color is None:
            continue
        for axis in (bars, heat):
            axis.axvspan(index - 0.5, index + 0.5, color=color, alpha=0.12, zorder=0)
        for axis in (bars, heat):
            axis.get_xticklabels()[index].set_color(color)
            axis.get_xticklabels()[index].set_fontweight("bold")
    figure.supxlabel(
        f"Source: {directory.name}; {manifest['created_at']}\n"
        "Green column: baseline (1, 0, 0) = 100−t. Blue column: actor prompt (3, 1, 2). "
        "Constants are a fixed grid, not fit to these logs. "
        "The score rises with γ and α and falls with β.",
        fontsize=8,
    )
    paths = _save(figure, destination, "reward_formula_sweep")
    plt.close(figure)
    return paths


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

    paths, counts = plot_baseline(completed, manifest, directory, destination)
    sweep = formula_sweep(completed)
    paths.extend(plot_formula_sweep(sweep, directory, manifest, destination))
    write_json(destination / "plot_data.json", dict(
        source=str(directory), model_digests=manifest["model_digests"],
        prompt_hashes=manifest["config"]["prompt_hashes"], completed_by_cutoff=counts,
        completed=len(completed), planned=len(rows), rows=rows,
        formula_sweep=sweep,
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

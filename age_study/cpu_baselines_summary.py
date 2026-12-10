# Regenerate a matched replay table and figures from checkpoints while excluding interrupted
# comparison groups.
# Run python -m age_study.cpu_baselines_summary results/final_baselines_cpu. Reads saved records,
# verifies replay, and uses Matplotlib for figures.
# Tests: age_study/tests/test_cpu_baselines.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/68).
# Added regression coverage: age_study/tests/test_cpu_evidence_regressions.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/73).
# Remaining coverage: Direct regeneration of CPU figures remains untested.

"""Rebuild matched-only tables and presentation figures without Ollama."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from age_study.common import make_env, player_y, step_outcome
from age_study.cpu_baselines import STRATEGIES, read_rows

LABELS = {
    "always_up": "Always advance",
    "greedy": "Greedy controller",
    "quick": "Quick LLM",
    "deliberate": "Budgeted deliberate LLM",
}


def divide(total, count):
    return total / count if count else None


def verify_episodes(episodes, horizon):
    for row in episodes:
        label = f'{row["board_id"]} / {row["strategy"]}'
        env, actual = make_env(row["difficulty"], row["seed"], row["prefix"])
        start_y = player_y(env)
        final_y, peak, collisions, crossed = start_y, start_y, 0, False
        if actual != row["actual_seed"] or start_y != row["start_y"]:
            raise ValueError(f"Start differs from episode record for {label}")
        for turn in row["turns"]:
            env, collision, crossed, _ = step_outcome(env, turn["action"])
            final_y = 9 if crossed else player_y(env)
            if (collision, crossed, final_y) != (turn["collision"], turn["crossing"], turn["y"]):
                raise ValueError(f"Replay transition differs for {label}")
            peak = max(peak, final_y)
            collisions += collision
        turns = len(row["turns"])
        expected = (turns, final_y, final_y - start_y, peak - start_y, collisions, crossed)
        recorded = tuple(row[k] for k in ("environment_turns", "final_y", "progress",
                                          "max_progress", "collisions", "crossing"))
        if recorded != expected or turns > horizon:
            raise ValueError(f"Replay summary differs for {label}")
        if row["completed"] and turns != horizon and not env.terminal:
            raise ValueError(f"Completed episode ended before the horizon for {label}")


def matched_summary(config, episodes):
    planned = {b["id"]: b for b in config["boards"]}
    groups = defaultdict(dict)
    for row in episodes:
        board = planned[row["board_id"]]
        strategy = row["strategy"]
        group = groups[board["id"]]
        if strategy not in STRATEGIES or strategy in group:
            raise ValueError(f"Unexpected strategy or duplicate result for {board['id']}")
        if any(row[k] != board[k] for k in ("difficulty", "seed", "actual_seed", "prefix")):
            raise ValueError(f"Result start differs from the manifest for {board['id']}")
        group[strategy] = row
    matched = [b for b in planned if len(groups[b]) == len(STRATEGIES)
               and all(r["completed"] for r in groups[b].values())]
    coverage = {b: {s: ("complete" if groups[b][s]["completed"] else "interrupted")
                    if s in groups[b] else "missing" for s in STRATEGIES} for b in planned}
    summary = []
    for subset in ("all", "E", "H"):
        for strategy in STRATEGIES:
            rows = [groups[b][strategy] for b in matched
                    if subset == "all" or planned[b]["difficulty"] == subset]
            max_calls = sum(r["model_calls"] for r in rows)
            token_calls = sum(r["calls_with_tokens"] for r in rows)
            summary.append({
                "subset": subset, "strategy": strategy, "boards": len(rows),
                "crossings": sum(r["crossing"] for r in rows) if rows else None,
                "mean_progress": mean(r["progress"] for r in rows) if rows else None,
                "mean_collisions": mean(r["collisions"] for r in rows) if rows else None,
                "mean_tokens_per_decision": divide(sum(r["generated_tokens"] for r in rows),
                                                   token_calls),
                "mean_latency_s_per_decision": divide(sum(r["inference_s"] for r in rows),
                                                      max_calls),
                "invalid_responses": sum(r["invalid_responses"] for r in rows) if rows else None,
                "truncated_responses": sum(r["truncated_responses"] for r in rows) if rows else None,
                "timed_out_responses": sum(r["timed_out_responses"] for r in rows) if rows else None,
                "model_errors": sum(r["errors"] for r in rows) if rows else None,
                "model_calls": max_calls, "calls_with_tokens": token_calls,
            })
    return summary, coverage


def plot(output, overall, config):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    charcoal, paper, blue = "#26313A", "#FAF8F2", "#547A96"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                         "text.color": charcoal, "axes.labelcolor": charcoal,
                         "xtick.color": charcoal, "ytick.color": charcoal,
                         "figure.facecolor": paper, "axes.facecolor": paper,
                         "svg.fonttype": "none"})

    def save(figure, name):
        for ext in ("png", "svg"):
            figure.savefig(output / f"{name}.{ext}", dpi=210, facecolor=paper)
        plt.close(figure)

    n = overall[0]["boards"]
    if not n:
        return
    gameplay = config["protocol"] == "gameplay"
    unit = "matched starts" if gameplay else "matched snapshots"
    subtitle = f"{n} {unit} per strategy · Up to {config['horizon']} turns"
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    fig.subplots_adjust(left=.33, right=.92, bottom=.20, top=.76)
    fig.text(.045, .91, "Freeway gameplay progress" if gameplay else "Freeway decision replay",
             size=21, weight="bold")
    fig.text(.045, .825, subtitle, size=12)
    values = [row["mean_progress"] for row in overall]
    ax.barh(list(range(len(values))), values, color=blue, height=.55)
    ax.set_yticks(range(len(values)), [LABELS[row["strategy"]] for row in overall])
    ax.invert_yaxis()
    ax.set_xlabel("Mean net progress (lane rows)", labelpad=10)
    span = max(max(values) - min(values), 1)
    ax.set_xlim(min(0, min(values) - .23 * span), max(0, max(values) + .21 * span))
    if min(values) < 0:
        ax.axvline(0, color="#B5BDC1", linewidth=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="both", length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, value in enumerate(values):
        offset = -7 if value < 0 else 7
        ax.annotate(f"{value:.2f}", (value, i), xytext=(offset, 0), textcoords="offset points",
                    ha="right" if value < 0 else "left", va="center", weight="bold")
    deliberate = next(r for r in overall if r["strategy"] == "deliberate")
    if deliberate["truncated_responses"]:
        truncated = deliberate["truncated_responses"]
        calls = deliberate["model_calls"]
        fig.text(.045, .035, f"Deliberate truncations: {truncated}/{calls} calls. "
                 "Unusable replies fell back to Stay.", size=10)
    save(fig, "mean_progress")

    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    fig.subplots_adjust(left=.045, right=.955, bottom=.18, top=.70)
    fig.text(.045, .89, "Freeway collisions and inference cost", size=20, weight="bold")
    fig.text(.045, .79, subtitle, size=12)
    fig.text(.045, .095, "Tokens include reasoning. CPU latency is elapsed time per model call.",
             size=10)
    ax.axis("off")
    cells = [
        [LABELS[r["strategy"]], metric(r["mean_collisions"]),
         metric(r["mean_tokens_per_decision"]), metric(r["mean_latency_s_per_decision"])]
        for r in overall
    ]
    table = ax.table(cellText=cells, colLabels=["Strategy", "Mean collisions",
                     "Tokens / call", "Seconds / call"], cellLoc="right",
                     colWidths=[.34, .20, .21, .25], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor("#E5EDF1" if row == 0 else paper)
        cell.set_edgecolor(paper)
        cell.set_text_props(color=charcoal, weight="bold" if row == 0 else "normal",
                            ha="left" if col == 0 else "right")
    save(fig, "collision_and_cost")


def metric(value):
    return "—" if value is None else f"{value:.2f}"


def pilot_summary(calls):
    groups = defaultdict(list)
    for row in calls:
        key = (row.get("prompt_variant", "actor"), row["strategy"],
               row["request"]["options"]["num_predict"])
        groups[key].append(row)
    output = []
    for (variant, mode, cap), rows in groups.items():
        measured = [r for r in rows if r["tokens"] is not None]
        output.append(dict(
            prompt=variant, mode=mode, cap=cap, calls=len(rows),
            valid=sum(bool(r["action"]) for r in rows),
            invalid=sum(r["invalid"] for r in rows), truncated=sum(r["truncated"] for r in rows),
            timed_out=sum(r["timed_out"] for r in rows),
            mean_prompt_s=mean(r["prompt_s"] for r in measured) if measured else None,
            mean_latency_s=mean(r["latency_s"] for r in rows),
            generated_tokens_per_s=divide(sum(r["tokens"] for r in measured),
                                          sum(r["generation_s"] for r in measured)),
        ))
    return output


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    config = json.loads((output / "config.json").read_text())
    raw = output / "episodes.jsonl"
    episodes = read_rows(raw) if raw.exists() else []
    verify_episodes(episodes, config["horizon"])
    summary, coverage = matched_summary(config, episodes)
    write_csv(output / "summary.csv", summary)
    pilot = output / "pilot.jsonl"
    if pilot.exists():
        write_csv(output / "pilot_summary.csv", pilot_summary(read_rows(pilot)))
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    plot(output, summary[:len(STRATEGIES)], config)


if __name__ == "__main__":
    main()

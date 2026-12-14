"""Rebuild the saved 30-episode actor/advisor table and explanatory figure.

Run: python -m train_efficient_reasoning.analysis.actor_advisor --output-dir DIR
Inputs: the evidence/actor_advisor_30 manifest and unmodified trajectories, plus
the previously published plot_data.json. Outputs: CSV/Markdown aggregate table,
exact figure values, PNG/SVG figure, and validation JSON. No model calls. Every
episode is replayed; incomplete, missing, duplicated or changed cells fail closed.
Tests: train_efficient_reasoning/tests/test_saved_analysis.py. This analysis is
nested so adding it does not alter the live runner's top-level source hash set.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from train_efficient_reasoning.run_baselines import (
    CUTOFFS, SEEDS, summary_rows, validate_episode, validate_grid,
)
from train_efficient_reasoning.run_single_experiment import read_json

PACKAGE = Path(__file__).resolve().parents[1]
EVIDENCE = PACKAGE / "evidence/actor_advisor_30"
PUBLISHED = PACKAGE / "figures/baselines_8b_run01/plot_data.json"


def aggregate(rows):
    """Require the complete matched grid; timeouts are completed non-crossings."""
    expected = {(s, p) for s in SEEDS for p in CUTOFFS}
    if len(rows) != len(expected) or {(r['seed'], r['time_pressure']) for r in rows} != expected:
        raise ValueError("Expected exactly one episode per map and reveal rate")
    if any(r['status'] != 'completed' or r['reward'] is None for r in rows):
        raise ValueError("Incomplete episodes cannot enter this complete-sweep table")
    result = []
    for rate in sorted(CUTOFFS):
        group = [r for r in rows if r['time_pressure'] == rate]
        crossed = sum(bool(r['success']) for r in group)
        result.append(dict(
            words_per_turn=rate, completed=len(group), crossed=crossed,
            completion_rate=crossed / len(group),
            mean_reward=sum(r['reward'] for r in group) / len(group),
            mean_crashes=sum(r['collisions'] for r in group) / len(group),
            total_crashes=sum(r['collisions'] for r in group),
        ))
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_examples(rows):
    """First map crossing at 64 and timing out at 8: an explicit illustrative rule."""
    lookup = {(r['seed'], r['time_pressure']): r for r in rows}
    for seed in sorted(SEEDS):
        if lookup[seed, 64]['success'] and not lookup[seed, 8]['success']:
            return [lookup[seed, 8], lookup[seed, 64]]
    raise ValueError("No contrasting examples satisfy the declared selection rule")


def trace_values(directory, examples):
    """Retain shown prefix size, its age, action and collision for every turn."""
    values = []
    for row in examples:
        episode = read_json(directory / row['log_path'])
        cycles = {cycle['id']: cycle for cycle in episode['observer_cycles']}
        for step in episode['steps']:
            cycle = cycles[step['observer_cycle_id']]
            after = step['observation_after'].get('state', {})
            y = after.get('player_states')
            if y is None and step['done'] and episode['summary']['success']:
                y = 9
            values.append(dict(
                seed=row['seed'], words_per_turn=row['time_pressure'],
                turn=step['turn'], cycle=cycle['id'],
                shown_words=step['revealed_token_count'], trace_words=cycle['token_count'],
                advice_age=step['observation_before']['game_turn'] - cycle['observation']['game_turn'],
                action=step['action'], player_y=y, crash=int(step['collision']),
            ))
    return values


def plot_examples(values, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(12, 8), layout='constrained')
    for col, rate in enumerate((8, 64)):
        group = [v for v in values if v['words_per_turn'] == rate]
        turns = [v['turn'] for v in group]
        crashes = [v for v in group if v['crash']]
        axes[0, col].plot(turns, [v['player_y'] for v in group], color='#245c91')
        axes[0, col].scatter([v['turn'] for v in crashes], [v['player_y'] for v in crashes],
                             color='#ba3434', marker='x', s=20, label='Crash')
        axes[0, col].set(ylim=(-.4, 9.5), ylabel='Player lane after move',
                         title=f"Map {group[0]['seed']} | {rate} new words/turn | {len(group)} turns")
        axes[0, col].legend(loc='upper left', fontsize=8)
        axes[1, col].step(turns, [v['shown_words'] for v in group], where='mid', label='Shown prefix')
        axes[1, col].plot(turns, [v['trace_words'] for v in group], color='0.6', ls=':', label='Full advice length')
        axes[1, col].set(ylabel='Whitespace words')
        axes[1, col].legend(fontsize=8)
        # Each symbol is an executed move; the right scale shows the age of the
        # board that generated the advice, while the actor sees a fresh board.
        for action, lane, color in [('U', 1, '#1c804f'), ('S', 0, '#856412'), ('D', -1, '#683b93')]:
            selected = [v['turn'] for v in group if v['action'] == action]
            axes[2, col].scatter(selected, [lane] * len(selected), s=15, color=color)
        axes[2, col].set(yticks=[-1, 0, 1], yticklabels=['D', 'S', 'U'], ylim=(-1.5, 1.5),
                         ylabel='Executed action', xlabel='Game turn')
        age = axes[2, col].twinx()
        age.plot(turns, [v['advice_age'] for v in group], alpha=.3, color='black')
        age.set_ylabel('Advice board age (turns)', fontsize=8)
        for axis in axes[:, col]:
            axis.set_xlim(.5, max(turns) + .5)
            axis.grid(alpha=.15)
    figure.suptitle('Contrasting saved episodes: advice availability and decisions', fontsize=14)
    figure.supxlabel('Illustrations selected by a stated rule; separate model responses and unequal episode lengths.\n'
                       'Prefix resets mark new advisor calls. These examples do not isolate a causal effect.', fontsize=9)
    for suffix in ('png', 'svg'):
        figure.savefig(destination / f'advice_over_time.{suffix}', dpi=180)
    plt.close(figure)


def analyze(directory, output_dir, published=PUBLISHED):
    directory, destination = Path(directory), Path(output_dir)
    manifest = read_json(directory / 'manifest.json')
    validate_grid(manifest)
    # Replay before using saved metrics. Validate against the historical manifest,
    # rather than silently applying today's prompts to an earlier experiment.
    for job in manifest['jobs']:
        if job['status'] != 'completed' or not job['log_path']:
            raise ValueError('All 30 saved episodes must be present and completed')
        validate_episode(read_json(directory / job['log_path']), job, manifest)
    rows = summary_rows(directory, manifest)
    if rows != read_json(published)['rows']:
        raise ValueError('Regenerated rows differ from the published 30-episode sweep')
    table = aggregate(rows)
    examples = select_examples(rows)
    values = trace_values(directory, examples)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'by_reveal_rate.csv', table)
    write_csv(destination / 'trace_values.csv', values)
    lines = ['| New words/turn | Finished episodes | Crossed | Completion rate | Mean reward | Mean crashes | Total crashes |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    lines += [f"| {r['words_per_turn']} | {r['completed']}/5 | {r['crossed']}/5 | {r['completion_rate']:.0%} | {r['mean_reward']:.1f} | {r['mean_crashes']:.1f} | {r['total_crashes']} |" for r in table]
    (destination / 'results.md').write_text('\n'.join(lines) + '\n')
    sources = ['manifest.json', 'summary.csv'] + [j['log_path'] for j in manifest['jobs']]
    validation = dict(verified_episodes=len(rows), published_rows_match=True,
                      reward='100 - turns; timeout turns=100',
                      completion='crossing, distinct from a completed timeout episode',
                      selection_rule='First map in selector order crossing at 64 and not crossing at 8',
                      examples=[r['log_path'] for r in examples],
                      sha256={p: hashlib.sha256((directory / p).read_bytes()).hexdigest() for p in sources})
    (destination / 'analysis.json').write_text(json.dumps(validation, indent=2) + '\n')
    plot_examples(values, destination)
    print(f'PASS: replayed {len(rows)} episodes; exact match to published rows; wrote {destination}')
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir', type=Path, default=EVIDENCE)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.log_dir, args.output_dir)


if __name__ == '__main__':
    main()

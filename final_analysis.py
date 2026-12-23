"""Build the final cross-room matrix and matched-budget learning curves."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('results')
OUTPUT = ROOT / 'final-analysis'
ENVS = ('MiniGrid-MultiRoom-N2-S4-v0', 'MiniGrid-MultiRoom-N4-S5-v1', 'MiniGrid-MultiRoom-N6-v0')


def read(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix():
    rows = []
    for directory in ('cross-room-earlier-models', 'cross-room-dqn-and-tabular',
                      'n6-backward-transfer', 'n6-common-test', 'n6-dqn-cross-room'):
        for row in read(ROOT / directory / 'summary.csv'):
            if directory in ('n6-backward-transfer', 'n6-common-test'):
                row['condition'] = 'n6-' + row['condition']
            rows.append(row)
    write(OUTPUT / 'cross-room-summary.csv', rows)
    names = ['n2-tabular', 'n2-linear', 'n2-dqn', 'n4-tabular', 'n4-direct-linear',
             'n4-curriculum', 'n4-dqn', 'n6-tabular-shaped', 'n6-linear-shaped', 'n6-linear-transfer', 'n6-dqn']
    labels = ['N2 tabular', 'N2 linear (tuned)', 'N2 DQN', 'N4 tabular', 'N4 direct linear',
              'N2 → N4 curriculum', 'N4 DQN', 'N6 tabular', 'N6 direct linear', 'N2 → N4 → N6 curriculum', 'N6 DQN']
    lookup = {(row['condition'], row['env']): 100 * float(row['success_rate_mean']) for row in rows}
    values = np.array([[lookup[name, env] for env in ENVS] for name in names])
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    image = ax.imshow(values, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    ax.set(xticks=range(3), xticklabels=['N2 test', 'N4 test', 'N6 test'], yticks=range(len(labels)), yticklabels=labels,
           title='Cross-room success on common held-out layouts (%)')
    for i in range(len(labels)):
        for j in range(3):
            ax.text(j, i, f'{values[i,j]:.1f}', ha='center', va='center', color='white' if values[i,j] > 60 else '#1e293b')
    fig.colorbar(image, ax=ax, label='Success (%)')
    fig.savefig(OUTPUT / 'cross-room-matrix.png', dpi=170)
    plt.close(fig)


def learning_curves():
    groups = {
        'N2': [('Tabular Q', ROOT/'n2-comparison/tabular-shaped'), ('Linear Q', ROOT/'n2-comparison/linear-shaped'),
               ('DQN', [ROOT/'n2-dqn-pilot/dqn-shaped', ROOT/'n2-dqn-extra/dqn-shaped'])],
        'N4': [('Tabular Q', ROOT/'n4-curriculum/tabular-shaped'), ('Linear Q', ROOT/'n4-curriculum/linear-shaped'),
               ('Curriculum', ROOT/'n4-curriculum/linear-transfer'), ('DQN', ROOT/'n4-dqn/dqn-shaped')],
        'N6': [('Tabular Q', ROOT/'n6-curriculum/tabular-shaped'), ('Linear Q', ROOT/'n6-curriculum/linear-shaped'),
               ('Curriculum', ROOT/'n6-curriculum/linear-transfer'), ('DQN', ROOT/'n6-dqn/dqn-shaped')],
    }
    colors = {'Tabular Q':'#4477AA','Linear Q':'#228833','Curriculum':'#CC6677','DQN':'#AA4499'}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, constrained_layout=True)
    convergence = []
    for ax, (env, conditions) in zip(axes, groups.items()):
        for label, paths in conditions:
            if isinstance(paths, Path): paths = [paths]
            runs = [read(path) for root in paths for path in sorted(root.glob('seed-*/evaluation.csv'))]
            assert len(runs) == 5, (env, label, len(runs))
            episodes = np.array([int(row['episode']) for row in runs[0]])
            assert all([int(row['episode']) for row in run] == episodes.tolist() for run in runs)
            values = 100*np.array([[float(row['success_rate']) for row in run] for run in runs])
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(episodes, mean, marker='o', ms=3, label=label, color=colors[label])
            ax.fill_between(episodes, np.clip(mean-std,0,100), np.clip(mean+std,0,100), color=colors[label], alpha=.13)
            reached = [episodes[np.flatnonzero(v >= 50)[0]] for v in values if np.any(v >= 50)]
            convergence.append({'environment':env,'method':label,'seeds_reaching_50_percent':len(reached),
                                'mean_first_episode_reaching_50_percent':float(np.mean(reached)) if reached else '',
                                'std_first_episode_reaching_50_percent':float(np.std(reached)) if reached else ''})
        baseline = next(row for row in read(ROOT/'random-baseline/summary.csv')
                        if row['environment'] == env and row['split'] == 'validation')
        ax.axhline(100*float(baseline['success_rate_mean']), color='#64748b', linestyle='--', label='Random')
        ax.set(title=env, xlabel='Training episodes', ylim=(0, 105)); ax.grid(alpha=.2); ax.legend(fontsize=8)
    axes[0].set_ylabel('Validation success (%)'); fig.suptitle('Five-seed learning curves (mean ± std)')
    fig.savefig(OUTPUT / 'all-learning-curves.png', dpi=170); plt.close(fig)
    write(OUTPUT / 'threshold-50.csv', convergence)


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    matrix()
    learning_curves()

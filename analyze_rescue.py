"""Summarize the paired stagnation-rescue confirmation experiments."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for n in (2, 4, 6):
        with (args.results / f'n{n}-rescue-confirmation' / 'summary.csv').open(newline='') as file:
            runs = list(csv.DictReader(file))
        for condition in dict.fromkeys(r['condition'] for r in runs):
            group = [r for r in runs if r['condition'] == condition]
            if sorted(int(r['seed']) for r in group) != list(range(5)):
                raise ValueError('Expected all five training seeds')
            successes = np.array([float(r['success']) for r in group]) * 100
            rows.append({'rooms': n, 'condition': condition, 'success_mean': successes.mean(),
                         'success_std': successes.std(), 'success_min': successes.min(),
                         'mean_steps': np.mean([float(r['steps']) for r in group])})
    with (args.output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    x = np.arange(3)
    for i, (condition, label, color) in enumerate((
        ('dqn-reactive', 'Original DQN', '#4477AA'),
        ('dqn-masked', '+ Action masking', '#EE9944'),
        ('dqn-masked-rescue', '+ Masking and stagnation rescue', '#228833'),
    )):
        group = [r for r in rows if r['condition'] == condition]
        ax.bar(x+(i-1)*0.24, [r['success_mean'] for r in group], width=0.23,
               yerr=[r['success_std'] for r in group], capsize=3, label=label, color=color)
    ax.set(xticks=x, xticklabels=['Two rooms', 'Four rooms', 'Six rooms'], ylim=(0, 105),
           ylabel='Success rate (%)', title='DQN policy interventions on fresh matched test layouts')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
    ax.grid(axis='y', alpha=0.2)
    fig.savefig(args.output / 'comparison.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()

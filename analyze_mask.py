"""Summarize the fresh paired action-mask diagnostic experiments."""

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
    records = []
    for n in (2, 4, 6):
        for family in ('', '-linear'):
            path = args.results / f'n{n}{family}-mask-confirmation' / 'summary.csv'
            with path.open(newline='') as file:
                rows = list(csv.DictReader(file))
            for condition in dict.fromkeys(row['condition'] for row in rows):
                if condition.endswith('-masked'):
                    continue
                masked = 'dqn-masked' if condition == 'dqn-reactive' else condition + '-masked'
                original = {int(r['seed']): float(r['success']) for r in rows if r['condition'] == condition}
                treatment = {int(r['seed']): float(r['success']) for r in rows if r['condition'] == masked}
                if original.keys() != treatment.keys() or len(original) != 5:
                    raise ValueError(f'Expected five matched seeds: {path}, {condition}')
                a = np.array([original[s] for s in sorted(original)]) * 100
                b = np.array([treatment[s] for s in sorted(original)]) * 100
                records.append({'rooms': n, 'condition': condition, 'reactive_mean': a.mean(),
                                'reactive_std': a.std(), 'masked_mean': b.mean(), 'masked_std': b.std(),
                                'paired_gain_mean': (b-a).mean(), 'paired_gain_std': (b-a).std()})
    with (args.output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    names = {'dqn-reactive': 'DQN', 'linear-selected': 'Tuned linear Q',
             'linear-direct': 'Direct linear Q', 'linear-curriculum': 'Curriculum linear Q'}
    labels = [f"N{r['rooms']} · {names[r['condition']]}" for r in records]
    y = np.arange(len(records))
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.barh(y-0.18, [r['reactive_mean'] for r in records], height=0.34,
            xerr=[r['reactive_std'] for r in records], label='Original policy', color='#4477AA', capsize=3)
    ax.barh(y+0.18, [r['masked_mean'] for r in records], height=0.34,
            xerr=[r['masked_std'] for r in records], label='Observation-based action mask', color='#228833', capsize=3)
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 105), xlabel='Success rate (%)',
           title='Action masking on fresh matched layouts (mean ± std across five seeds)')
    ax.invert_yaxis()
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=0.2)
    fig.savefig(args.output / 'comparison.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()

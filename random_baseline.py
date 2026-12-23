"""Four-action random baseline on the validation and main test layouts."""

import csv
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  Registers MiniGrid environments.
import numpy as np

from agents import ACTIONS

SETS = {'N2': ('MiniGrid-MultiRoom-N2-S4-v0', 3_950_000_000),
        'N4': ('MiniGrid-MultiRoom-N4-S5-v1', 3_600_000_000),
        'N6': ('MiniGrid-MultiRoom-N6-v0', 3_900_000_000)}
VALIDATION_SEED_BASE = 1_000_000_000


def run(env_id, seed_base, policy_seed):
    env, rng = gym.make(env_id), np.random.default_rng(policy_seed)
    returns = []
    for episode in range(100):
        env.reset(seed=seed_base + episode)
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(ACTIONS[rng.integers(len(ACTIONS))])
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(np.array(returns) > 0)), float(np.mean(returns))


rows = []
for room, (env_id, test_base) in SETS.items():
    for split, base in (('test', test_base), ('validation', VALIDATION_SEED_BASE)):
        values = np.array([run(env_id, base, seed) for seed in range(5)])
        (sm, rm), (ss, rs) = values.mean(axis=0), values.std(axis=0)
        rows.append({'environment': room, 'split': split, 'success_rate_mean': sm,
                     'success_rate_std': ss, 'mean_return_mean': rm, 'mean_return_std': rs})

output = Path('results/random-baseline')
output.mkdir(parents=True, exist_ok=True)
with (output / 'summary.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

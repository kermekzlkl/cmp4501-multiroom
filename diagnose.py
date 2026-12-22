"""Measure where saved MultiRoom navigation policies stall on held-out layouts."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import minigrid  # Registers environments.
import numpy as np

from agents import load_agent
from train import run_episode


class NavigationDiagnostics(gym.Wrapper):
    """Collect trajectory diagnostics without changing the agent's observations."""

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.position = tuple(self.unwrapped.agent_pos)
        self.visited = {self.position}
        self.moves = 0
        self.revisits = 0
        self.no_new_cell = 0
        self.longest_no_new_cell = 0
        self.rooms = set()
        self.record_room()
        return result

    def record_room(self):
        x, y = self.position
        for index, room in enumerate(self.unwrapped.rooms):
            left, top = room.top
            width, height = room.size
            # Shared door/wall cells do not count as entering either interior.
            if left < x < left + width - 1 and top < y < top + height - 1:
                self.rooms.add(index)

    def step(self, action):
        result = self.env.step(action)
        position = tuple(self.unwrapped.agent_pos)
        if position != self.position:
            self.moves += 1
            self.revisits += position in self.visited
        if position in self.visited:
            self.no_new_cell += 1
        else:
            self.no_new_cell = 0
            self.visited.add(position)
        self.longest_no_new_cell = max(self.longest_no_new_cell, self.no_new_cell)
        self.position = position
        self.record_room()
        return result

    def metrics(self):
        return {
            'unique_cells': len(self.visited),
            'moves': self.moves,
            'revisit_moves': self.revisits,
            'revisit_fraction': self.revisits / max(1, self.moves),
            'rooms_visited': len(self.rooms),
            'farthest_room': max(self.rooms, default=-1) + 1,
            'longest_no_new_cell': self.longest_no_new_cell,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--env', default='MiniGrid-MultiRoom-N6-v0')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--test-seed-base', type=int, required=True)
    parser.add_argument('--policy-seed', type=int, default=12345)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mask-impossible', action='store_true', help='Evaluate with observation-based action masking')
    parser.add_argument('--resume', action='store_true', help='Reuse completely evaluated models in an interrupted run')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    models = json.loads(args.manifest.read_text())
    config = json.loads(json.dumps(vars(args), default=str))
    config.pop('resume')
    output = args.output / 'episodes.csv'
    rows = []
    if args.resume:
        if json.loads((args.output / 'config.json').read_text()) != config or json.loads((args.output / 'models.json').read_text()) != models:
            parser.error('resume requires the original evaluation configuration and manifest')
        if output.exists():
            with output.open(newline='') as file:
                rows = list(csv.DictReader(file))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(config, indent=2))
        (args.output / 'models.json').write_text(json.dumps(models, indent=2))
    completed = {(r['condition'], int(r['seed']), r['model']) for r in rows}
    env = NavigationDiagnostics(gym.make(args.env))
    try:
        for model in models:
            if (model['condition'], int(model['seed']), model['model']) in completed:
                continue
            agent = load_agent(model['model'])
            if args.mask_impossible or model.get("masked", False):
                agent.action_mask = True
            agent.rescue_after = int(model.get("rescue_after", 0))
            agent.rescue_epsilon = float(model.get("rescue_epsilon", 0.5))
            if agent.rescue_after < 0 or not 0 <= agent.rescue_epsilon <= 1:
                raise ValueError("Invalid rescue settings in manifest")
            rng = np.random.default_rng(args.policy_seed)
            for layout_seed in range(args.test_seed_base, args.test_seed_base + args.episodes):
                reward, steps = run_episode(env, agent, layout_seed, rng, 0.0)
                rows.append({**model, 'layout_seed': layout_seed, 'success': int(reward > 0),
                             'return': reward, 'steps': steps, **env.metrics()})
            temporary = output.with_suffix('.tmp')
            with temporary.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(output)
            print(model['condition'], model['seed'], 'complete', flush=True)
    finally:
        env.close()
    summary = []
    metrics = ('success', 'return', 'steps', 'unique_cells', 'moves', 'revisit_moves',
               'revisit_fraction', 'rooms_visited', 'farthest_room', 'longest_no_new_cell')
    for condition, seed in dict.fromkeys((row['condition'], int(row['seed'])) for row in rows):
        group = [row for row in rows if row['condition'] == condition and int(row['seed']) == seed]
        summary.append({'condition': condition, 'seed': seed,
                        **{metric: float(np.mean([float(row[metric]) for row in group])) for metric in metrics}})
    with (args.output / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    main()

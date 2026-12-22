"""Regression checks for local odometry and memory-enabled DQN checkpoints."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gymnasium as gym
import minigrid
import numpy as np
import torch
from minigrid.core.constants import OBJECT_TO_IDX

from agents import ACTIONS, CLOSED_DOOR, OPEN_DOOR, EpisodicVisitMemory, choose_action, load_agent, navigation_action_mask
from dqn import DQNAgent
from diagnose import NavigationDiagnostics
from train import run_episode


class VisitMemoryTests(unittest.TestCase):
    def test_real_multiroom_coordinates_and_projection(self):
        rng = np.random.default_rng(2026)
        for env_id in ('MiniGrid-MultiRoom-N2-S4-v0',
                       'MiniGrid-MultiRoom-N4-S5-v1',
                       'MiniGrid-MultiRoom-N6-v0'):
            env = gym.make(env_id)
            try:
                for seed in range(5):
                    obs, _ = env.reset(seed=seed)
                    memory = EpisodicVisitMemory()
                    origin = np.array(env.unwrapped.agent_pos)
                    visits = Counter({tuple(origin): 1})
                    while True:
                        state = memory.encode(obs)
                        self.assertEqual(state.shape, (98,))
                        self.assertEqual(state.dtype, np.uint8)
                        expected = np.zeros((7, 7), dtype=np.uint8)
                        for pos, count in visits.items():
                            x, y = env.unwrapped.get_view_coords(*pos)
                            if 0 <= x < 7 and 0 <= y < 7:
                                expected[x, y] = min(count, 3)
                        np.testing.assert_array_equal(state[49:].reshape(7, 7), expected)
                        before = tuple(env.unwrapped.agent_pos)
                        action = int(rng.integers(len(ACTIONS)))
                        next_obs, _, terminated, truncated, _ = env.step(ACTIONS[action])
                        memory.advance(action, obs)
                        obs = next_obs
                        after = tuple(env.unwrapped.agent_pos)
                        if after != before:
                            visits[after] += 1
                        self.assertEqual(memory.position, tuple(np.array(after) - origin))
                        if terminated or truncated:
                            break
            finally:
                env.close()

    def test_action_mask_exploration_and_target(self):
        cases = np.zeros((4, 49), dtype=np.uint8)
        cases[:, 26] = [OBJECT_TO_IDX['wall'], CLOSED_DOOR, OPEN_DOOR, OBJECT_TO_IDX['goal']]
        np.testing.assert_array_equal(navigation_action_mask(cases), [
            [True, True, False, False], [True, True, False, True],
            [True, True, True, False], [True, True, True, False],
        ])
        agent = DQNAgent(action_mask=True)
        with torch.no_grad():
            for network in (agent.network, agent.target):
                for parameter in network.parameters():
                    parameter.zero_()
                network[-1].bias.copy_(torch.tensor([1., 2., 100., 99.]))
        rng = np.random.default_rng(42)
        for state, expected in zip(cases, (1, 3, 2, 2)):
            self.assertEqual(choose_action(agent, state, 0.0, rng), expected)
            for _ in range(30):
                self.assertTrue(navigation_action_mask(state[None, :])[0, choose_action(agent, state, 1.0, rng)])
        agent.warmup = agent.batch_size = agent.update_every = 1
        with patch('dqn.F.smooth_l1_loss', wraps=torch.nn.functional.smooth_l1_loss) as loss:
            agent.update(cases[0], 1, 0.0, cases[0], False)
            np.testing.assert_allclose(loss.call_args.args[1].numpy(), [2 * agent.gamma])

    def test_stagnation_rescue_changes_stuck_policy(self):
        class TurningPolicy:
            action_mask = True
            rescue_epsilon = 1.0
            rescue_after = 0

            def values(self, state):
                return np.array([4., 3., 2., 1.])

        env = NavigationDiagnostics(gym.make('MiniGrid-MultiRoom-N2-S4-v0'))
        agent = TurningPolicy()
        try:
            run_episode(env, agent, 0, np.random.default_rng(12345), 0.0)
            self.assertEqual(env.metrics()['unique_cells'], 1)
            agent.rescue_after = 3
            run_episode(env, agent, 0, np.random.default_rng(12345), 0.0)
            self.assertGreater(env.metrics()['unique_cells'], 1)
        finally:
            env.close()

    def test_policy_versions_and_training_state_roundtrip(self):
        with TemporaryDirectory() as directory:
            for memory, mask in ((False, False), (True, False), (False, True), (True, True)):
                agent = DQNAgent(seed=8, memory=memory, action_mask=mask)
                rng = np.random.default_rng(8)
                state = rng.integers(0, 3, size=98 if memory else 49, dtype=np.uint8)
                for step in range(520):
                    agent.update(state, step % 4, 0.1, state, False)
                policy = Path(directory) / 'policy.npz'
                training = Path(directory) / 'training.pt'
                agent.save_policy(policy)
                agent.save_training_state(training)
                loaded = load_agent(policy, alpha=0.001)
                self.assertEqual(loaded.memory, memory)
                self.assertEqual(loaded.action_mask, mask)
                np.testing.assert_array_equal(agent.values(state), loaded.values(state))
                loaded.load_training_state(training)
                for step in range(12):
                    agent.update(state, step % 4, 0.2, state, False)
                    loaded.update(state, step % 4, 0.2, state, False)
                np.testing.assert_array_equal(agent.values(state), loaded.values(state))


if __name__ == '__main__':
    unittest.main()

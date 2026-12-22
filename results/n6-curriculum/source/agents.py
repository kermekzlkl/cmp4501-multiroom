"""Tabular and linear approximate Q-learning for local MiniGrid observations."""

from collections import defaultdict

import numpy as np
from minigrid.core.actions import Actions
from minigrid.core.constants import OBJECT_TO_IDX, STATE_TO_IDX


# MultiRoom needs navigation and door activation only.
ACTIONS = (Actions.left, Actions.right, Actions.forward, Actions.toggle)
# Separate open and closed doors while ignoring irrelevant door colors.
OPEN_DOOR = len(OBJECT_TO_IDX)
CLOSED_DOOR = OPEN_DOOR + 1
N_OBJECT_TYPES = CLOSED_DOOR + 1


def encode_observation(observation):
    """Return an egocentric categorical grid, independent of global coordinates."""
    image = observation["image"]
    objects = image[:, :, 0].copy()
    doors = objects == OBJECT_TO_IDX["door"]
    opened = image[:, :, 2] == STATE_TO_IDX["open"]
    objects[doors & opened] = OPEN_DOOR
    objects[doors & ~opened] = CLOSED_DOOR
    return objects


def linear_features(state):
    """One-hot object categories at each visible cell, plus a bias feature."""
    encoded = np.eye(N_OBJECT_TYPES, dtype=np.float64)[state].ravel()
    features = np.concatenate(([1.0], encoded))
    # Normalize so the learning rate is independent of the number of cells.
    return features / np.sqrt(state.size + 1)


class TabularQAgent:
    def __init__(self, alpha=0.1, gamma=0.99):
        self.alpha = alpha
        self.gamma = gamma
        self.q = defaultdict(lambda: np.zeros(len(ACTIONS)))

    def values(self, state):
        return self.q.get(state.tobytes(), np.zeros(len(ACTIONS)))

    def update(self, state, action, reward, next_state, done):
        values = self.q[state.tobytes()]
        target = reward if done else reward + self.gamma * self.values(next_state).max()
        values[action] += self.alpha * (target - values[action])


class LinearQAgent:
    def __init__(self, alpha=0.1, gamma=0.99, view_size=7):
        self.alpha = alpha
        self.gamma = gamma
        self.weights = np.zeros((len(ACTIONS), 1 + view_size**2 * N_OBJECT_TYPES))

    def values(self, state):
        return self.weights @ linear_features(state)

    def update(self, state, action, reward, next_state, done):
        features = linear_features(state)
        prediction = self.weights[action] @ features
        target = reward if done else reward + self.gamma * self.values(next_state).max()
        self.weights[action] += self.alpha * (target - prediction) * features


def load_agent(path, alpha=0.1, gamma=0.99):
    """Load a saved model without pickle, optionally restoring learning settings."""
    with np.load(path, allow_pickle=False) as data:
        if "dqn_version" in data.files:
            from dqn import DQNAgent
            agent = DQNAgent(alpha=alpha, gamma=gamma)
            agent.load_policy(data)
        elif "weights" in data.files:
            agent = LinearQAgent(alpha=alpha, gamma=gamma)
            agent.weights = data["weights"]
        else:
            agent = TabularQAgent(alpha=alpha, gamma=gamma)
            for state, values in zip(data["states"], data["values"]):
                agent.q[state.tobytes()] = values.copy()
    return agent


def choose_action(agent, state, epsilon, rng):
    """Epsilon-greedy, with random tie-breaking among equally valued actions."""
    if rng.random() < epsilon:
        return int(rng.integers(len(ACTIONS)))
    values = agent.values(state)
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))

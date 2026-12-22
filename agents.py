"""Tabular and linear approximate Q-learning for local MiniGrid observations."""

from collections import defaultdict

import numpy as np
from minigrid.core.actions import Actions
from minigrid.core.constants import DIR_TO_VEC, OBJECT_TO_IDX, STATE_TO_IDX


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


class EpisodicVisitMemory:
    """Track visited cells relative to the episode's starting position."""

    # MiniGrid images use (x, y), with the agent at (3, 6).
    offsets = tuple(
        tuple((int((6-y)*dx - (x-3)*dy), int((6-y)*dy + (x-3)*dx))
              for x in range(7) for y in range(7))
        for dx, dy in DIR_TO_VEC
    )

    def __init__(self):
        self.position = (0, 0)
        self.visits = {self.position: 1}

    def advance(self, action, previous_observation):
        if ACTIONS[action] != Actions.forward:
            return
        front_object, _, door_state = previous_observation["image"][3, 5]
        moved = front_object in (OBJECT_TO_IDX["empty"], OBJECT_TO_IDX["goal"]) or (
            front_object == OBJECT_TO_IDX["door"] and door_state == STATE_TO_IDX["open"]
        )
        if moved:
            dx, dy = DIR_TO_VEC[int(previous_observation["direction"])]
            x, y = self.position
            self.position = (x + int(dx), y + int(dy))
            self.visits[self.position] = min(3, self.visits.get(self.position, 0) + 1)

    def encode(self, observation):
        x, y = self.position
        offsets = self.offsets[int(observation["direction"])]
        counts = np.fromiter((self.visits.get((x+dx, y+dy), 0) for dx, dy in offsets),
                             dtype=np.uint8, count=49)
        return np.concatenate((encode_observation(observation).ravel(), counts))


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
            agent = DQNAgent(
                alpha=alpha,
                gamma=gamma,
                memory=(int(data["dqn_version"]) == 2),
                action_mask=bool(data.get("dqn_action_mask", False)),
            )
            agent.load_policy(data)
        elif "weights" in data.files:
            agent = LinearQAgent(alpha=alpha, gamma=gamma)
            agent.weights = data["weights"]
        else:
            agent = TabularQAgent(alpha=alpha, gamma=gamma)
            for state, values in zip(data["states"], data["values"]):
                agent.q[state.tobytes()] = values.copy()
    return agent


def navigation_action_mask(states):
    """Valid navigation actions from encoded local front cells (batch of flat states)."""
    front = states[:, 3 * 7 + 5]
    valid = np.ones((len(states), len(ACTIONS)), dtype=bool)
    valid[:, 2] = np.isin(front, (OBJECT_TO_IDX["empty"], OBJECT_TO_IDX["goal"], OPEN_DOOR))
    valid[:, 3] = front == CLOSED_DOOR
    return valid


def choose_action(agent, state, epsilon, rng):
    """Epsilon-greedy, with random tie-breaking among equally valued actions."""
    valid = navigation_action_mask(state.reshape(1, -1))[0] if getattr(agent, "action_mask", False) else None
    if rng.random() < epsilon:
        return int(rng.choice(np.flatnonzero(valid))) if valid is not None else int(rng.integers(len(ACTIONS)))
    values = agent.values(state)
    if valid is not None:
        values = np.where(valid, values, -np.inf)
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))

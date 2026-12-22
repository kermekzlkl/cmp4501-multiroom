"""Deep Q-learning with experience replay and a target network."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents import ACTIONS, N_OBJECT_TYPES, navigation_action_mask


class DQNAgent:
    """A small MLP using the same local categorical features as linear Q-learning."""

    def __init__(self, alpha=0.001, gamma=0.99, seed=0, memory=False, action_mask=False):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.gamma = gamma
        self.memory = memory
        self.action_mask = action_mask
        input_size = 1 + 49 * N_OBJECT_TYPES + (49 if memory else 0)
        self.rng = np.random.default_rng(seed)
        self.network = nn.Sequential(nn.Linear(input_size, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))
        self.target = nn.Sequential(nn.Linear(input_size, 64), nn.ReLU(),
                                    nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))
        self.target.load_state_dict(self.network.state_dict())
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=alpha)
        self.capacity = 20_000
        self.states = np.zeros((self.capacity, 98 if memory else 49), dtype=np.uint8)
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.steps = 0
        self.size = 0
        self.batch_size = 64
        self.warmup = 500
        self.update_every = 4
        self.target_every = 1000

    def features(self, states):
        states = states.reshape(-1, 98 if self.memory else 49)
        cells = torch.as_tensor(states[:, :49], dtype=torch.long)
        one_hot = F.one_hot(cells, num_classes=N_OBJECT_TYPES).flatten(1).float()
        bias = torch.ones((len(cells), 1), dtype=torch.float32)
        features = torch.cat((bias, one_hot), dim=1)
        if self.memory:
            visits = torch.as_tensor(states[:, 49:], dtype=torch.float32) / 3.0
            features = torch.cat((features, visits), dim=1)
        return features / np.sqrt(50)

    def values(self, state):
        with torch.no_grad():
            return self.network(self.features(state))[0].numpy()

    def update(self, state, action, reward, next_state, done):
        index = self.steps % self.capacity
        self.states[index] = state.ravel()
        self.next_states[index] = next_state.ravel()
        self.actions[index] = action
        self.rewards[index] = reward
        self.dones[index] = done
        self.steps += 1
        self.size = min(self.size + 1, self.capacity)
        if self.size >= self.warmup and self.steps % self.update_every == 0:
            indices = self.rng.choice(self.size, self.batch_size, replace=False)
            states = self.features(self.states[indices])
            next_states = self.features(self.next_states[indices])
            actions = torch.from_numpy(self.actions[indices])
            rewards = torch.from_numpy(self.rewards[indices])
            dones = torch.from_numpy(self.dones[indices])
            predictions = self.network(states).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                next_values = self.target(next_states)
                if self.action_mask:
                    valid = torch.from_numpy(navigation_action_mask(self.next_states[indices]))
                    next_values = next_values.masked_fill(~valid, -torch.inf)
                targets = rewards + self.gamma * (1.0 - dones) * next_values.max(dim=1).values
            loss = F.smooth_l1_loss(predictions, targets)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
            self.optimizer.step()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.network.state_dict())

    def save_policy(self, path):
        arrays = {key: tensor.detach().numpy() for key, tensor in self.network.state_dict().items()}
        if self.action_mask:
            arrays["dqn_action_mask"] = np.array(True)
        np.savez_compressed(path, dqn_version=np.array(2 if self.memory else 1), **arrays)

    def load_policy(self, data):
        if int(data["dqn_version"]) != (2 if self.memory else 1):
            raise ValueError("Unsupported DQN model version")
        state = {key: torch.from_numpy(data[key]) for key in self.network.state_dict()}
        self.network.load_state_dict(state)
        self.target.load_state_dict(state)

    def save_training_state(self, path):
        # The policy checkpoint is separate; this captures the additional learning state.
        state = {"target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "steps": self.steps, "size": self.size, "rng": json.dumps(self.rng.bit_generator.state),
                 "torch_rng": torch.get_rng_state()}
        for name in ("states", "next_states", "actions", "rewards", "dones"):
            state[name] = torch.from_numpy(getattr(self, name)[:self.size].copy())
        torch.save(state, path)

    def load_training_state(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        self.size = state["size"]
        self.rng.bit_generator.state = json.loads(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        for name in ("states", "next_states", "actions", "rewards", "dones"):
            getattr(self, name)[:self.size] = state[name].numpy()

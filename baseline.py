"""Evaluate a uniformly random agent on MiniGrid MultiRoom."""

import argparse

import gymnasium as gym
import minigrid  # Registers MiniGrid environments.
import numpy as np


def evaluate(env_id: str, episodes: int, seed: int) -> dict:
    env = gym.make(env_id)
    returns, lengths = [], []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            env.reset(seed=episode_seed)
            env.action_space.seed(episode_seed)
            total_reward, steps = 0.0, 0
            while True:
                _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                total_reward += reward
                steps += 1
                if terminated or truncated:
                    break
            returns.append(total_reward)
            lengths.append(steps)
    finally:
        env.close()
    return {
        "success_rate": float(np.mean(np.asarray(returns) > 0)),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(lengths)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="MiniGrid-MultiRoom-N2-S4-v0")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    metrics = evaluate(args.env, args.episodes, args.seed)
    print(f"Environment: {args.env} | Episodes: {args.episodes} | Seed: {args.seed}")
    print(f"Success rate: {metrics['success_rate']:.1%}")
    print(f"Mean return: {metrics['mean_return']:.4f}")
    print(f"Mean steps: {metrics['mean_steps']:.1f}")


if __name__ == "__main__":
    main()

"""Evaluate a saved agent and optionally record a short MiniGrid rollout."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np

from agents import LinearQAgent, TabularQAgent
from train import evaluate, run_episode, save_video


def load_agent(path):
    with np.load(path, allow_pickle=False) as data:
        if "weights" in data.files:
            agent = LinearQAgent()
            agent.weights = data["weights"]
        else:
            agent = TabularQAgent()
            for state, values in zip(data["states"], data["values"]):
                agent.q[state.tobytes()] = values.copy()
    return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--env", default="MiniGrid-MultiRoom-N2-S4-v0")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--test-seed-base", type=int, default=2_000_000_000)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--video-seed", type=int, default=1_000_000_000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    agent = load_agent(args.model)
    env = gym.make(args.env, render_mode="rgb_array" if args.video else None)
    try:
        print(json.dumps(evaluate(env, agent, args.episodes, seed_base=args.test_seed_base), indent=2))
        if args.video:
            frames = []
            reward, steps = run_episode(env, agent, args.video_seed, np.random.default_rng(12345), 0.0,
                                        frame_callback=frames.append)
            save_video(frames, args.video)
            print(f"Video episode: reward={reward:.4f}, steps={steps}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

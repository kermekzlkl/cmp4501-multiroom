"""Evaluate a saved agent and optionally record a short MiniGrid rollout."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np

from agents import load_agent
from train import evaluate, run_episode, save_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--env", default="MiniGrid-MultiRoom-N2-S4-v0")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--test-seed-base", type=int, default=2_000_000_000)
    parser.add_argument("--policy-seed", type=int, default=12345)
    parser.add_argument("--action-mask", action="store_true", help="Apply observation-based navigation action masking")
    parser.add_argument("--rescue-after", type=int, default=0, help="After this many steps without a new cell, temporarily explore")
    parser.add_argument("--rescue-epsilon", type=float, default=0.5)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--video-seed", type=int, default=1_000_000_000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.rescue_after < 0 or not 0 <= args.rescue_epsilon <= 1:
        parser.error("invalid rescue settings")
    agent = load_agent(args.model)
    agent.rescue_after = args.rescue_after
    agent.rescue_epsilon = args.rescue_epsilon
    if args.action_mask:
        agent.action_mask = True
    env = gym.make(args.env, render_mode="rgb_array" if args.video else None)
    try:
        print(json.dumps(evaluate(env, agent, args.episodes, seed_base=args.test_seed_base, policy_seed=args.policy_seed), indent=2))
        if args.video:
            frames = []
            reward, steps = run_episode(env, agent, args.video_seed, np.random.default_rng(args.policy_seed), 0.0,
                                        frame_callback=frames.append)
            save_video(frames, args.video)
            print(f"Video episode: reward={reward:.4f}, steps={steps}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

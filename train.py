"""Train and evaluate the two Q-learning agents on held-out room layouts."""

import argparse
from collections import deque
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess

import gymnasium as gym
import minigrid  # Registers environments.
import numpy as np

from agents import ACTIONS, EpisodicVisitMemory, LinearQAgent, TabularQAgent, choose_action, encode_observation, load_agent


def goal_distances(env):
    """Shortest walkable-cell distances to the goal; doors count as traversable."""
    world = env.unwrapped
    goal = tuple(world.goal_pos)
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        x, y = queue.popleft()
        for neighbor in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            nx, ny = neighbor
            if not (0 <= nx < world.width and 0 <= ny < world.height) or neighbor in distances:
                continue
            obj = world.grid.get(nx, ny)
            if obj is None or obj.type in ("door", "goal") or obj.can_overlap():
                distances[neighbor] = distances[(x, y)] + 1
                queue.append(neighbor)
    return distances


def run_episode(env, agent, seed, rng, epsilon, training=False, shaping=False, frame_callback=None, progress_bonus=0.0):
    obs, _ = env.reset(seed=seed)
    uses_memory = getattr(agent, "memory", False)
    rescue_after = getattr(agent, "rescue_after", 0)
    rescue_epsilon = getattr(agent, "rescue_epsilon", 0.5)
    memory = EpisodicVisitMemory() if uses_memory or rescue_after else None
    state = memory.encode(obs) if uses_memory else encode_observation(obs)
    steps_without_discovery = 0
    if frame_callback is not None:
        frame_callback(env.render())
    visited = {tuple(env.unwrapped.agent_pos)}
    distances = goal_distances(env) if training and progress_bonus else None
    previous_distance = distances[tuple(env.unwrapped.agent_pos)] if distances is not None else 0
    opened = set()
    total_reward, steps = 0.0, 0
    while True:
        current_epsilon = max(epsilon, rescue_epsilon) if rescue_after and steps_without_discovery >= rescue_after else epsilon
        action = choose_action(agent, state, current_epsilon, rng)
        front_pos = tuple(env.unwrapped.front_pos)
        door = env.unwrapped.grid.get(*front_pos)
        was_closed = door is not None and door.type == "door" and not door.is_open
        previous_obs = obs
        obs, reward, terminated, truncated, _ = env.step(ACTIONS[action])
        if frame_callback is not None:
            frame_callback(env.render())
        if memory is not None:
            previous_position = memory.position
            memory.advance(action, previous_obs)
            if rescue_after:
                discovered = memory.position != previous_position and memory.visits[memory.position] == 1
                steps_without_discovery = 0 if discovered else steps_without_discovery + 1
        next_state = memory.encode(obs) if uses_memory else encode_observation(obs)
        done = terminated or truncated
        learning_reward = reward
        if training and shaping:
            # Position and door status are used only by the training reward.
            position = tuple(env.unwrapped.agent_pos)
            learning_reward -= 0.01
            if position not in visited:
                learning_reward += 0.025
                visited.add(position)
            if was_closed and door.is_open and front_pos not in opened:
                learning_reward += 0.1
                opened.add(front_pos)
        if distances is not None:
            distance = distances[tuple(env.unwrapped.agent_pos)]
            learning_reward += progress_bonus * (previous_distance - distance)
            previous_distance = distance
        if training:
            agent.update(state, action, learning_reward, next_state, done)
        total_reward += reward
        steps += 1
        state = next_state
        if done:
            return total_reward, steps


def evaluate(env, agent, episodes, seed_base=1_000_000_000, policy_seed=12345):
    # Fixed, disjoint seeds are shared by all methods and training runs.
    rng = np.random.default_rng(policy_seed)
    results = [run_episode(env, agent, seed_base + i, rng, 0.0) for i in range(episodes)]
    returns, lengths = np.asarray(results).T
    return {
        "success_rate": float(np.mean(returns > 0)),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(lengths)),
    }


def save_model(agent, path):
    if isinstance(agent, LinearQAgent):
        np.savez_compressed(path, weights=agent.weights)
    elif isinstance(agent, TabularQAgent):
        keys = list(agent.q)
        states = np.array([np.frombuffer(key, dtype=np.uint8) for key in keys], dtype=np.uint8)
        values = np.array([agent.q[key] for key in keys])
        np.savez_compressed(path, states=states, values=values)
    else:
        agent.save_policy(path)


def save_video(frames, output):
    fps = max(4, (len(frames) + 19) // 20)
    height, width = frames[0].shape[:2]
    # Hold the final frame when a successful episode is very short.
    frames.extend([frames[-1]] * max(0, 10 * fps - len(frames)))
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    subprocess.run(command, input=np.asarray(frames, dtype=np.uint8).tobytes(), check=True)


def train(args):
    if args.agent == "dqn":
        from dqn import DQNAgent
        agent = DQNAgent(alpha=args.alpha, gamma=args.gamma, seed=args.seed, memory=args.memory, action_mask=args.action_mask)
    else:
        agent_class = TabularQAgent if args.agent == "tabular" else LinearQAgent
        agent = agent_class(alpha=args.alpha, gamma=args.gamma)
    if args.init_model is not None and not args.resume_run:
        pretrained = load_agent(args.init_model, args.alpha, args.gamma)
        if type(pretrained) is not type(agent):
            raise ValueError("Initial model is incompatible with this agent")
        if args.agent == "dqn":
            agent.network.load_state_dict(pretrained.network.state_dict())
            agent.target.load_state_dict(agent.network.state_dict())
            if args.init_training_state is not None:
                agent.load_training_state(args.init_training_state)
                for group in agent.optimizer.param_groups:
                    group["lr"] = args.alpha
        else:
            if pretrained.weights.shape != agent.weights.shape or not np.isfinite(pretrained.weights).all():
                raise ValueError("Initial model is incompatible with this agent")
            agent.weights[:] = pretrained.weights
    env = gym.make(args.env, render_mode="rgb_array" if args.record_videos else None)
    rng = np.random.default_rng(args.seed)
    layout_rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    progress_path = args.output / "progress.json"
    config = json.loads(json.dumps(vars(args), default=str))
    config.pop("resume_run")
    rows = []
    video_rows = []
    best_score = (-1.0, -1.0)
    best_agent = None
    best_episode = 0
    start_episode = 0
    try:
        if args.resume_run:
            if json.loads(config_path.read_text()) != config:
                raise ValueError("Resume requires unchanged run configuration")
            progress = json.loads(progress_path.read_text())
            last_episode = progress["episode"]
            start_episode = last_episode + 1
            agent = load_agent(args.output / f"checkpoint-{last_episode}.npz", args.alpha, args.gamma)
            best_episode = progress["best_episode"]
            best_agent = load_agent(args.output / f"checkpoint-{best_episode}.npz", args.alpha, args.gamma)
            if args.agent == "dqn":
                agent.load_training_state(args.output / f"training-state-{last_episode}.pt")
            best_score = tuple(progress["best_score"])
            rows = progress["rows"]
            video_rows = progress["video_rows"]
            rng.bit_generator.state = progress["rng"]
            layout_rng.bit_generator.state = progress["layout_rng"]
            # Preserve files written after the last committed checkpoint, even if interrupted in a video.
            uncommitted = [path for path in args.output.glob("checkpoint-*.npz") if int(path.stem.split("-")[-1]) > last_episode]
            uncommitted += [path for path in args.output.glob("training-state-*.pt") if int(path.stem.split("-")[-1]) > last_episode]
            uncommitted += [path for path in (args.output / "videos").glob("episode-*.mp4") if int(path.stem.split("-")[-1]) > last_episode]
            if uncommitted:
                archive = args.output / "interrupted-checkpoints"
                attempt = 1
                while (archive / str(attempt)).exists():
                    attempt += 1
                archive = archive / str(attempt)
                archive.mkdir(parents=True)
                for path in uncommitted:
                    path.rename(archive / path.name)
            if video_rows:
                with (args.output / "video_manifest.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(video_rows[0]))
                    writer.writeheader()
                    writer.writerows(video_rows)
            save_model(best_agent, args.output / "best-model.npz")
            (args.output / "best-validation.json").write_text(json.dumps(next(row for row in rows if row["episode"] == best_episode), indent=2))
            print(f"Resuming after episode {last_episode}", flush=True)
        else:
            if config_path.exists():
                raise FileExistsError(f"Choose a new output directory: {args.output}")
            config_path.write_text(json.dumps(config, indent=2))
            if args.init_model is not None:
                shutil.copy2(args.init_model, args.output / "initial-model.npz")
        for episode in range(start_episode, args.episodes + 1):
            if episode > 0:
                epsilon = max(args.epsilon_min, args.epsilon_start * args.epsilon_decay ** (episode - 1))
                layout_seed = int(layout_rng.integers(args.training_seed_base, args.training_seed_base + 1_000_000_000))
                run_episode(env, agent, layout_seed, rng, epsilon, training=True, shaping=args.shaping,
                            progress_bonus=args.progress_bonus)
            is_milestone = episode in (0, args.episodes // 2, args.episodes)
            is_best = False
            if episode % args.eval_every == 0 or episode == args.episodes or is_milestone:
                metrics = evaluate(env, agent, args.eval_episodes)
                rows.append({"episode": episode, **metrics})
                print(f"{args.agent} episode {episode}: {metrics}", flush=True)
                save_model(agent, args.output / f"checkpoint-{episode}.npz")
                if args.agent == "dqn":
                    agent.save_training_state(args.output / f"training-state-{episode}.pt")
                score = (metrics["success_rate"], metrics["mean_return"])
                if score > best_score:
                    best_score = score
                    best_agent = copy.deepcopy(agent)
                    best_episode = episode
                    is_best = True
                    save_model(best_agent, args.output / "best-model.npz")
                    (args.output / "best-validation.json").write_text(json.dumps(rows[-1], indent=2))
                if args.record_videos and (is_milestone or is_best):
                    frames = []
                    reward, steps = run_episode(env, agent, args.video_seed, np.random.default_rng(12345),
                                                0.0, frame_callback=frames.append)
                    video_path = args.output / "videos" / f"episode-{episode}.mp4"
                    save_video(frames, video_path)
                    video_rows.append({"episode": episode, "layout_seed": args.video_seed,
                                       "return": reward, "steps": steps, "file": str(video_path.relative_to(args.output))})
                    with (args.output / "video_manifest.csv").open("w", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=list(video_rows[0]))
                        writer.writeheader()
                        writer.writerows(video_rows)
                # Commit the full learning state only after checkpoint and video files are complete.
                progress = {"episode": episode, "best_episode": best_episode, "best_score": best_score,
                            "rows": rows, "video_rows": video_rows, "rng": rng.bit_generator.state,
                            "layout_rng": layout_rng.bit_generator.state}
                temporary = progress_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(progress))
                temporary.replace(progress_path)
        save_model(agent, args.output / "model.npz")
        test_metrics = evaluate(env, agent, args.eval_episodes, seed_base=args.test_seed_base)
        (args.output / "test.json").write_text(json.dumps(test_metrics, indent=2))
        print(f"{args.agent} final test: {test_metrics}", flush=True)
        best_test = evaluate(env, best_agent, args.eval_episodes, seed_base=args.test_seed_base)
        (args.output / "best-test.json").write_text(json.dumps(best_test, indent=2))
        print(f"{args.agent} best validation checkpoint test: {best_test}", flush=True)
        with (args.output / "evaluation.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("tabular", "linear", "dqn"), required=True)
    parser.add_argument("--env", default="MiniGrid-MultiRoom-N2-S4-v0")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.998)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--shaping", action="store_true")
    parser.add_argument("--memory", action="store_true", help="Use egocentric episodic visit counts with DQN")
    parser.add_argument("--action-mask", action="store_true", help="Mask nonproductive navigation actions during DQN training and evaluation")
    parser.add_argument("--record-videos", action="store_true")
    parser.add_argument("--video-seed", type=int, default=1_000_000_000)
    parser.add_argument("--test-seed-base", type=int, default=2_000_000_000)
    parser.add_argument("--init-model", type=Path, help="Pretrained linear or DQN weights")
    parser.add_argument("--init-training-state", type=Path, help="Matching local DQN replay/optimizer/target checkpoint")
    parser.add_argument("--training-seed-base", type=int, default=0, help="Start of the billion-layout training seed range")
    parser.add_argument("--progress-bonus", type=float, default=0.0, help="Reward coefficient for reducing shortest-path distance")
    parser.add_argument("--resume-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.memory or args.action_mask) and args.agent != "dqn":
        parser.error("--memory and --action-mask require --agent dqn")
    if args.init_training_state is not None and (args.agent != "dqn" or args.init_model is None):
        parser.error("--init-training-state requires DQN and --init-model")
    if args.training_seed_base < 0:
        parser.error("training seed base must be nonnegative")
    if args.init_model is not None and args.agent == "tabular":
        parser.error("--init-model requires --agent linear or dqn")
    if not np.isfinite(args.progress_bonus) or args.progress_bonus < 0:
        parser.error("--progress-bonus must be finite and nonnegative")
    if min(args.episodes, args.eval_every, args.eval_episodes) < 1:
        parser.error("episode counts and evaluation interval must be positive")
    if not (0 < args.alpha <= 1 and 0 <= args.gamma <= 1 and 0 <= args.epsilon_min <= args.epsilon_start <= 1 and 0 < args.epsilon_decay <= 1):
        parser.error("invalid learning or exploration parameters")
    train(args)


if __name__ == "__main__":
    main()

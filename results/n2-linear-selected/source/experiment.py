"""Run the five-seed comparison and reward-shaping ablation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import gymnasium as gym
import minigrid
import numpy as np

from agents import TabularQAgent
from train import evaluate


CONDITIONS = (("tabular", True), ("linear", True), ("linear", False))


def run(args, agent, shaping, seed):
    condition = f"{agent}-{'shaped' if shaping else 'original'}"
    output = args.output / condition / f"seed-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).with_name("train.py")),
               "--agent", agent, "--env", args.env, "--episodes", str(args.episodes),
               "--seed", str(seed), "--eval-every", str(args.eval_every),
               "--eval-episodes", str(args.eval_episodes), "--alpha", str(args.alpha),
               "--epsilon-decay", str(args.epsilon_decay), "--test-seed-base", str(args.test_seed_base),
               "--output", str(output)]
    if shaping:
        command.append("--shaping")
    if seed == args.seeds[0]:
        command.append("--record-videos")
    with (output / "training.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    metrics = json.loads((output / ("best-test.json" if args.select_best else "test.json")).read_text())
    print(f"{condition} seed {seed}: {metrics}", flush=True)
    return {"condition": condition, "seed": seed, **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="MiniGrid-MultiRoom-N2-S4-v0")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--epsilon-decay", type=float, default=0.998)
    parser.add_argument("--test-seed-base", type=int, default=2_000_000_000)
    parser.add_argument("--select-best", action="store_true", help="Report the checkpoint selected on validation success and return")
    parser.add_argument("--conditions", nargs="+", choices=["tabular-shaped", "linear-shaped", "linear-original"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose a new output directory to preserve previous experiments")
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "source"
    source.mkdir(exist_ok=True)
    for name in ("agents.py", "train.py", "experiment.py", "evaluate.py", "plot_results.py", "requirements.txt"):
        shutil.copy2(Path(__file__).with_name(name), source / name)
    tasks = [(agent, shaping, seed) for agent, shaping in CONDITIONS for seed in args.seeds
             if args.conditions is None or f"{agent}-{'shaped' if shaping else 'original'}" in args.conditions]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run, args, *task) for task in tasks]
        rows = [future.result() for future in futures]
    env = gym.make(args.env)
    try:
        for seed in args.seeds:
            # A zero-valued Q table with random tie-breaking is a uniform random agent.
            metrics = evaluate(env, TabularQAgent(), args.eval_episodes,
                               seed_base=args.test_seed_base, policy_seed=12345 + seed)
            rows.append({"condition": "random", "seed": seed, **metrics})
    finally:
        env.close()
    with (args.output / "test_runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for condition in dict.fromkeys(row["condition"] for row in rows):
        group = [row for row in rows if row["condition"] == condition]
        result = {"condition": condition}
        for metric in ("success_rate", "mean_return", "mean_steps"):
            values = [row[metric] for row in group]
            result[f"{metric}_mean"] = float(np.mean(values))
            result[f"{metric}_std"] = float(np.std(values))
        summary.append(result)
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()

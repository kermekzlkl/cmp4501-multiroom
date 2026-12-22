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
from evaluate import load_agent


def run(args, condition, seed):
    agent = "tabular" if condition == "tabular-shaped" else "dqn" if condition.startswith("dqn-") else "linear"
    shaping = condition != "linear-original"
    output = args.output / condition / f"seed-{seed}"
    result_name = "best-test.json" if args.select_best else "test.json"
    resume_run = False
    if args.resume and output.exists():
        if all((output / name).is_file() for name in (result_name, "evaluation.csv", "model.npz", "best-model.npz")):
            metrics = json.loads((output / result_name).read_text())
            print(f"{condition} seed {seed}: reused completed run", flush=True)
            return {"condition": condition, "seed": seed, **metrics}
        if (output / "progress.json").is_file():
            resume_run = True
        else:
            archive = args.output / "interrupted" / condition
            archive.mkdir(parents=True, exist_ok=True)
            attempt = 1
            while (archive / f"seed-{seed}-attempt-{attempt}").exists():
                attempt += 1
            output.rename(archive / f"seed-{seed}-attempt-{attempt}")
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).with_name("train.py")),
               "--agent", agent, "--env", args.env, "--episodes", str(args.episodes),
               "--seed", str(seed), "--eval-every", str(args.eval_every),
               "--eval-episodes", str(args.eval_episodes), "--alpha", str(args.dqn_alpha if agent == "dqn" else args.alpha),
               "--epsilon-start", str(args.epsilon_start), "--epsilon-decay", str(args.epsilon_decay), "--test-seed-base", str(args.test_seed_base),
               "--output", str(output), "--training-seed-base", str(args.training_seed_base)]
    if shaping:
        command.append("--shaping")
    if condition in ("dqn-memory", "dqn-memory-masked"):
        command.append("--memory")
    if condition.endswith("-masked"):
        command.append("--action-mask")
    if "transfer" in condition:
        source = args.transfer_source / f"seed-{seed}"
        command.extend(["--init-model", str(source / "best-model.npz")])
        if condition == "dqn-transfer-state-masked":
            episode = json.loads((source / "best-validation.json").read_text())["episode"]
            command.extend(["--init-training-state", str(source / f"training-state-{episode}.pt")])
    if condition.endswith("-progress"):
        command.extend(["--progress-bonus", str(args.progress_bonus)])
    if seed == args.seeds[0]:
        command.append("--record-videos")
    if resume_run:
        command.append("--resume-run")
    with (output / "training.log").open("a" if resume_run else "w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    metrics = json.loads((output / result_name).read_text())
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
    parser.add_argument("--dqn-alpha", type=float, default=0.001)
    parser.add_argument("--epsilon-decay", type=float, default=0.998)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--test-seed-base", type=int, default=2_000_000_000)
    parser.add_argument("--training-seed-base", type=int, default=0)
    parser.add_argument("--select-best", action="store_true", help="Report the checkpoint selected on validation success and return")
    parser.add_argument("--conditions", nargs="+", choices=["tabular-shaped", "linear-shaped", "linear-original", "linear-transfer", "dqn-shaped", "dqn-transfer", "dqn-transfer-progress", "dqn-memory", "dqn-masked", "dqn-memory-masked", "dqn-transfer-masked", "dqn-transfer-state-masked"])
    parser.add_argument("--transfer-source", type=Path, help="Directory containing seed-N/best-model.npz files")
    parser.add_argument("--progress-bonus", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs and preserve interrupted attempts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    conditions = args.conditions or ["tabular-shaped", "linear-shaped", "linear-original"]
    transfer_conditions = [condition for condition in conditions if "transfer" in condition]
    if transfer_conditions:
        if args.transfer_source is None:
            parser.error("transfer conditions require --transfer-source")
        for seed in args.seeds:
            if not (args.transfer_source / f"seed-{seed}" / "best-model.npz").is_file():
                parser.error(f"missing pretrained model for seed {seed}")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("choose a new output directory to preserve previous experiments")
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "source"
    config = args.output / "experiment.json"
    current = json.loads(json.dumps(vars(args), default=str))
    if args.resume:
        previous = json.loads(config.read_text())
        for key in ("workers", "resume"):
            previous.pop(key, None)
            current.pop(key, None)
        if previous != current:
            parser.error("resume requires the original experiment settings")
        for name in ("agents.py", "train.py", "evaluate.py", "dqn.py"):
            if (source / name).read_bytes() != Path(__file__).with_name(name).read_bytes():
                parser.error(f"training source changed: {name}")
    else:
        source.mkdir(exist_ok=True)
        for name in ("agents.py", "train.py", "experiment.py", "evaluate.py", "plot_results.py", "requirements.txt", "dqn.py"):
            shutil.copy2(Path(__file__).with_name(name), source / name)
        config.write_text(json.dumps(current, indent=2))
    tasks = [(condition, seed) for condition in conditions for seed in args.seeds]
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
            if transfer_conditions:
                initial_model = args.output / transfer_conditions[0] / f"seed-{seed}" / "checkpoint-0.npz"
                metrics = evaluate(env, load_agent(initial_model), args.eval_episodes, seed_base=args.test_seed_base)
                zero_shot = "linear-zero-shot" if transfer_conditions[0].startswith("linear-") else "dqn-zero-shot"
                if transfer_conditions[0].endswith("-masked"):
                    zero_shot = "dqn-masked-zero-shot"
                rows.append({"condition": zero_shot, "seed": seed, **metrics})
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

"""Evaluate saved models on other MultiRoom environments without further learning."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np

from agents import load_agent
from train import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of condition, seed and model paths")
    parser.add_argument("--env", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--test-seed-base", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue from already evaluated model/environment pairs")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    models = json.loads(args.manifest.read_text())
    config = json.loads(json.dumps(vars(args), default=str))
    config.pop("resume")
    results_path = args.output / "test_runs.csv"
    rows = []
    if args.resume:
        if json.loads((args.output / "config.json").read_text()) != config or json.loads((args.output / "models.json").read_text()) != models:
            parser.error("resume requires the same model manifest and evaluation settings")
        if results_path.exists():
            with results_path.open(newline="") as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                row["seed"] = int(row["seed"])
                for metric in ("success_rate", "mean_return", "mean_steps"):
                    row[metric] = float(row[metric])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(json.dumps(config, indent=2))
        (args.output / "models.json").write_text(json.dumps(models, indent=2))
    completed = {(row["env"], row["condition"], row["seed"], row["model"]) for row in rows}
    for env_id in args.env:
        env = gym.make(env_id)
        try:
            for model in models:
                if (env_id, model["condition"], model["seed"], model["model"]) in completed:
                    continue
                metrics = evaluate(env, load_agent(model["model"]), args.episodes, seed_base=args.test_seed_base)
                row = {"env": env_id, **model, **metrics}
                rows.append(row)
                temporary = results_path.with_suffix(".tmp")
                with temporary.open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.replace(results_path)
                print(env_id, model["condition"], model["seed"], metrics, flush=True)
        finally:
            env.close()
    summary = []
    for env_id, condition in dict.fromkeys((row["env"], row["condition"]) for row in rows):
        group = [row for row in rows if row["env"] == env_id and row["condition"] == condition]
        result = {"env": env_id, "condition": condition}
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

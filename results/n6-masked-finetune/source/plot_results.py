"""Plot the multi-seed learning curves and final test results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "tabular-shaped": "Tabular Q + shaping",
    "linear-shaped": "Linear Q + shaping",
    "linear-original": "Linear Q (original reward)",
    "linear-transfer": "Linear Q (curriculum)",
    "linear-zero-shot": "Linear Q (zero-shot)",
    "dqn-shaped": "DQN + shaping",
    "dqn-memory": "DQN + episodic visit memory",
    "dqn-masked": "DQN + action masking",
    "dqn-memory-masked": "DQN + memory and action masking",
    "dqn-transfer-masked": "Masked DQN fine-tuning (weights)",
    "dqn-transfer-state-masked": "Masked DQN fine-tuning (full state)",
    "dqn-masked-zero-shot": "Masked DQN before fine-tuning",
    "dqn-transfer": "DQN continued training",
    "dqn-transfer-progress": "DQN + progress shaping",
    "dqn-zero-shot": "DQN before fine-tuning",
    "random": "Random agent",
}


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    config = next(root.glob("*/seed-*/config.json"))
    env_id = json.loads(config.read_text())["env"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for condition, label in LABELS.items():
        if condition in ("random", "linear-zero-shot", "dqn-zero-shot", "dqn-masked-zero-shot"):
            continue
        runs = [read_rows(path) for path in sorted((root / condition).glob("seed-*/evaluation.csv"))]
        if not runs:
            continue
        episodes = np.array([int(row["episode"]) for row in runs[0]])
        for ax, metric, ylabel in zip(axes, ("success_rate", "mean_return"), ("Success rate (%)", "Mean return")):
            values = np.array([[float(row[metric]) for row in run] for run in runs])
            if metric == "success_rate":
                values *= 100
            mean, std = values.mean(axis=0), values.std(axis=0)
            line, = ax.plot(episodes, mean, marker="o", label=label)
            ax.fill_between(episodes, np.maximum(mean - std, 0), mean + std, color=line.get_color(), alpha=.16)
            ax.set(xlabel="Training episodes", ylabel=ylabel)
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{env_id} — validation learning curves (mean ± std)")
    fig.savefig(root / "learning_curves.png", dpi=170)
    plt.close(fig)

    rows = read_rows(root / "summary.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    names = [LABELS[row["condition"]] for row in rows]
    means = [100 * float(row["success_rate_mean"]) for row in rows]
    stds = [100 * float(row["success_rate_std"]) for row in rows]
    ax.barh(names, means, xerr=stds, color=["#4477AA", "#228833", "#CC6677", "#999999"], capsize=4)
    ax.invert_yaxis()
    ax.set(xlabel="Test success rate (%)", xlim=(0, 100), title="Held-out test performance (mean ± std)")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(root / "test_success.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

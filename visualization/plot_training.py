"""Plotting tools for comparing Rocket Landing training and evaluation curves."""

from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def smooth(scalars: list[float] | np.ndarray, weight: float = 0.85) -> list[float]:
    """Exponential moving average smoothing."""
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def plot_monitor_logs(
    log_paths: dict[str, str],
    output_path: str = "visualization/training_curves.png",
    window_size: int = 50,
):
    """Plot comparative reward and episode length curves from Monitor CSVs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for label, csv_path in log_paths.items():
        p = Path(csv_path)
        if not p.exists():
            print(f"Warning: {csv_path} does not exist, skipping.")
            continue

        # Monitor CSV has 1 header line comment, then 'r,l,t'
        df = pd.read_csv(p, skiprows=1)
        if "r" not in df.columns:
            continue

        rewards = df["r"].values
        lengths = df["l"].values
        timesteps = np.cumsum(lengths)

        if len(rewards) == 0:
            continue

        # Rolling mean
        rolling_reward = pd.Series(rewards).rolling(window=window_size, min_periods=5).mean()
        rolling_length = pd.Series(lengths).rolling(window=window_size, min_periods=5).mean()

        axes[0].plot(timesteps, rolling_reward, label=label, linewidth=2)
        axes[1].plot(timesteps, rolling_length, label=label, linewidth=2)

    # Style Axis 0 (Rewards)
    axes[0].set_title("Training Reward Curve (Rolling Mean)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Timesteps", fontsize=11)
    axes[0].set_ylabel("Episode Reward", fontsize=11)
    axes[0].axhline(y=200, color="green", linestyle="--", alpha=0.7, label="Solved Threshold (200)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="lower right")

    # Style Axis 1 (Episode Lengths)
    axes[1].set_title("Episode Duration (Steps)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Timesteps", fontsize=11)
    axes[1].set_ylabel("Steps per Episode", fontsize=11)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved comparative training curves to: {output_path}")


def plot_eval_npz(
    eval_paths: dict[str, str],
    output_path: str = "visualization/eval_comparison.png",
):
    """Plot evaluation curves from SB3 evaluations.npz files."""
    plt.figure(figsize=(9, 5))

    for label, npz_path in eval_paths.items():
        p = Path(npz_path)
        if not p.exists():
            continue
        data = np.load(p)
        timesteps = data["timesteps"]
        results = data["results"]  # shape: (n_evals, n_eval_episodes)
        mean_rewards = np.mean(results, axis=1)
        std_rewards = np.std(results, axis=1)

        plt.plot(timesteps, mean_rewards, label=label, linewidth=2)
        plt.fill_between(
            timesteps,
            mean_rewards - std_rewards,
            mean_rewards + std_rewards,
            alpha=0.15,
        )

    plt.title("Deterministic Evaluation Reward vs Timesteps", fontsize=13, fontweight="bold")
    plt.xlabel("Timesteps", fontsize=11)
    plt.ylabel("Mean Test Reward", fontsize=11)
    plt.axhline(y=200, color="green", linestyle="--", alpha=0.7, label="Solved Benchmark (200)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved evaluation comparison to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training comparisons")
    parser.add_argument("--baseline-log", type=str, default="logs/ppo_baseline_seed42/train_monitor.csv")
    parser.add_argument("--shaped-log", type=str, default="logs/ppo_shaped_seed42/train_monitor.csv")
    parser.add_argument("--output", type=str, default="visualization/training_comparison.png")

    args = parser.parse_args()

    logs = {
        "Baseline PPO": args.baseline_log,
        "Shaped Reward PPO": args.shaped_log,
    }
    plot_monitor_logs(logs, output_path=args.output)


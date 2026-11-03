"""Automated pipeline to run baseline vs shaped-reward comparative experiments."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from agents.train import train
from agents.evaluate import evaluate_agent
from visualization.plot_training import plot_monitor_logs


def run_comparison(
    timesteps: int = 150000,
    eval_episodes: int = 50,
    seed: int = 42,
):
    print("=" * 60)
    print(" EXPERIMENT PIPELINE: BASELINE VS SHAPED REWARD PPO")
    print("=" * 60)

    # 1. Train Baseline Agent
    print("\n>>> Stage 1: Training Baseline PPO Agent...")
    train(
        config_path="configs/ppo_config.yaml",
        use_reward_shaping=False,
        total_timesteps=timesteps,
        seed=seed,
        run_name=f"baseline_seed{seed}",
        save_dir="experiments/baseline",
        logs_dir="experiments/baseline/logs",
    )

    # 2. Train Shaped Reward Agent
    print("\n>>> Stage 2: Training Shaped Reward PPO Agent...")
    train(
        config_path="configs/ppo_config.yaml",
        use_reward_shaping=True,
        total_timesteps=timesteps,
        seed=seed,
        run_name=f"shaped_seed{seed}",
        save_dir="experiments/shaped_reward",
        logs_dir="experiments/shaped_reward/logs",
    )

    # 3. Evaluate Both on Clean Unshaped Environment
    print("\n>>> Stage 3: Evaluating Both Agents (Deterministic Ground Truth)...")
    baseline_model = f"experiments/baseline/baseline_seed{seed}/best_model/best_model.zip"
    if not Path(baseline_model).exists():
        baseline_model = f"experiments/baseline/baseline_seed{seed}/final_model.zip"

    shaped_model = f"experiments/shaped_reward/shaped_seed{seed}/best_model/best_model.zip"
    if not Path(shaped_model).exists():
        shaped_model = f"experiments/shaped_reward/shaped_seed{seed}/final_model.zip"

    baseline_metrics = evaluate_agent(
        model_path=baseline_model,
        n_episodes=eval_episodes,
        seed=seed + 2000,
        output_json=f"experiments/baseline/eval_metrics.json",
    )

    shaped_metrics = evaluate_agent(
        model_path=shaped_model,
        n_episodes=eval_episodes,
        seed=seed + 2000,
        output_json=f"experiments/shaped_reward/eval_metrics.json",
    )

    # 4. Generate Comparative Plot
    print("\n>>> Stage 4: Generating Comparative Learning Curves...")
    log_map = {
        "Baseline PPO": f"experiments/baseline/logs/baseline_seed{seed}/train_monitor.csv",
        "Shaped Reward PPO": f"experiments/shaped_reward/logs/shaped_seed{seed}/train_monitor.csv",
    }
    plot_monitor_logs(
        log_paths=log_map,
        output_path="experiments/comparison_curve.png",
    )

    # 5. Summary Table
    print("\n" + "=" * 60)
    print(f"{'Metric':<30} | {'Baseline':<12} | {'Shaped Reward':<12}")
    print("-" * 60)
    print(f"{'Success Rate (%)':<30} | {baseline_metrics['success_rate_percent']:<12.1f} | {shaped_metrics['success_rate_percent']:<12.1f}")
    print(f"{'Crash Rate (%)':<30} | {baseline_metrics['crash_rate_percent']:<12.1f} | {shaped_metrics['crash_rate_percent']:<12.1f}")
    print(f"{'Mean Environment Reward':<30} | {baseline_metrics['mean_reward']:<12.2f} | {shaped_metrics['mean_reward']:<12.2f}")
    print(f"{'Mean Episode Length (steps)':<30} | {baseline_metrics['mean_episode_length']:<12.1f} | {shaped_metrics['mean_episode_length']:<12.1f}")
    print(f"{'Touchdown Speed':<30} | {baseline_metrics['mean_touchdown_speed']:<12.3f} | {shaped_metrics['mean_touchdown_speed']:<12.3f}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run comparison experiments")
    parser.add_argument("--timesteps", type=int, default=150000, help="Timesteps per experiment")
    parser.add_argument("--eval-episodes", type=int, default=50, help="Evaluation episodes")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    args = parser.parse_args()

    run_comparison(
        timesteps=args.timesteps,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )


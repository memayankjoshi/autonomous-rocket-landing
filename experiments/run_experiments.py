"""Automated pipeline to run comparative experiments across reward strategies."""

from __future__ import annotations
import argparse
from pathlib import Path
from agents.train import train
from agents.evaluate import evaluate_agent
from visualization.plot_training import plot_monitor_logs


def run_comparison(
    timesteps: int = 150000,
    eval_episodes: int = 50,
    seed: int = 42,
    include_custom: bool = False,
):
    print("=" * 65)
    print(" EXPERIMENT PIPELINE: BASELINE VS ADDITIVE SHAPED REWARD PPO")
    print("=" * 65)

    # 1. Train Baseline Agent (No shaping)
    print("\n>>> Stage 1: Training Baseline PPO Agent (Unshaped)...")
    train(
        config_path="configs/ppo_config.yaml",
        shaping_mode="none",
        total_timesteps=timesteps,
        seed=seed,
        run_name=f"baseline_seed{seed}",
        save_dir="experiments/baseline",
        logs_dir="experiments/baseline/logs",
    )

    # 2. Train Additive Shaped Reward Agent
    print("\n>>> Stage 2: Training Additive Shaped Reward PPO Agent...")
    train(
        config_path="configs/ppo_config.yaml",
        shaping_mode="additive",
        total_timesteps=timesteps,
        seed=seed,
        run_name=f"additive_seed{seed}",
        save_dir="experiments/shaped_reward",
        logs_dir="experiments/shaped_reward/logs",
    )

    # Optional 3: Custom replacement mode
    if include_custom:
        print("\n>>> Stage 2b: Training Custom Replacement PPO Agent...")
        train(
            config_path="configs/ppo_config.yaml",
            shaping_mode="custom",
            total_timesteps=timesteps,
            seed=seed,
            run_name=f"custom_seed{seed}",
            save_dir="experiments/custom_reward",
            logs_dir="experiments/custom_reward/logs",
        )

    # Evaluate Models on original clean LunarLander-v3
    print("\n>>> Stage 3: Evaluating Agents on Original LunarLander-v3...")

    def find_best_or_final(folder: str) -> str:
        best = Path(folder) / "best_model" / "best_model.zip"
        if best.exists():
            return str(best)
        return str(Path(folder) / "final_model.zip")

    baseline_model = find_best_or_final(f"experiments/baseline/baseline_seed{seed}")
    additive_model = find_best_or_final(f"experiments/shaped_reward/additive_seed{seed}")

    baseline_metrics = evaluate_agent(
        model_path=baseline_model,
        n_episodes=eval_episodes,
        seed=seed + 2000,
        output_json=f"experiments/baseline/eval_metrics.json",
    )

    additive_metrics = evaluate_agent(
        model_path=additive_model,
        n_episodes=eval_episodes,
        seed=seed + 2000,
        output_json=f"experiments/shaped_reward/eval_metrics.json",
    )

    log_map = {
        "Baseline PPO": f"experiments/baseline/logs/baseline_seed{seed}/train_monitor.csv",
        "Additive Shaped PPO": f"experiments/shaped_reward/logs/additive_seed{seed}/train_monitor.csv",
    }

    if include_custom:
        custom_model = find_best_or_final(f"experiments/custom_reward/custom_seed{seed}")
        custom_metrics = evaluate_agent(
            model_path=custom_model,
            n_episodes=eval_episodes,
            seed=seed + 2000,
            output_json=f"experiments/custom_reward/eval_metrics.json",
        )
        log_map["Custom Replacement PPO"] = f"experiments/custom_reward/logs/custom_seed{seed}/train_monitor.csv"

    # Plot comparative curves
    print("\n>>> Stage 4: Generating Comparative Learning Curves...")
    plot_monitor_logs(
        log_paths=log_map,
        output_path="experiments/comparison_curve.png",
    )

    # Print summary table
    print("\n" + "=" * 70)
    print(f"{'Metric':<32} | {'Baseline':<16} | {'Additive Shaped':<16}")
    print("-" * 70)
    print(f"{'Success Rate (%)':<32} | {baseline_metrics['success_rate_percent']:<16.1f} | {additive_metrics['success_rate_percent']:<16.1f}")
    print(f"{'Crash Rate (%)':<32} | {baseline_metrics['crash_rate_percent']:<16.1f} | {additive_metrics['crash_rate_percent']:<16.1f}")
    print(f"{'Timeout Rate (%)':<32} | {baseline_metrics['timeout_rate_percent']:<16.1f} | {additive_metrics['timeout_rate_percent']:<16.1f}")
    print(f"{'Mean Original Reward':<32} | {baseline_metrics['mean_original_reward']:<16.2f} | {additive_metrics['mean_original_reward']:<16.2f}")
    
    td_b = f"{baseline_metrics['mean_touchdown_speed']:.3f}" if baseline_metrics['mean_touchdown_speed'] is not None else "N/A"
    td_a = f"{additive_metrics['mean_touchdown_speed']:.3f}" if additive_metrics['mean_touchdown_speed'] is not None else "N/A"
    print(f"{'Touchdown Speed (success)':<32} | {td_b:<16} | {td_a:<16}")

    imp_b = f"{baseline_metrics['mean_impact_speed']:.3f}" if baseline_metrics['mean_impact_speed'] is not None else "N/A"
    imp_a = f"{additive_metrics['mean_impact_speed']:.3f}" if additive_metrics['mean_impact_speed'] is not None else "N/A"
    print(f"{'Impact Speed (crash)':<32} | {imp_b:<16} | {imp_a:<16}")

    print(f"{'Mean Episode Length':<32} | {baseline_metrics['mean_episode_length']:<16.1f} | {additive_metrics['mean_episode_length']:<16.1f}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run comparison experiments")
    parser.add_argument("--timesteps", type=int, default=150000, help="Timesteps per experiment")
    parser.add_argument("--eval-episodes", type=int, default=50, help="Evaluation episodes")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    parser.add_argument("--include-custom", action="store_true", help="Include custom replacement experiment")
    args = parser.parse_args()

    run_comparison(
        timesteps=args.timesteps,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        include_custom=args.include_custom,
    )

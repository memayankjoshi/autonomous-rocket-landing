"""Evaluation suite for trained Rocket Landing agents."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from stable_baselines3 import PPO

from environment.lunar_lander import make_rocket_env


def evaluate_agent(
    model_path: str,
    n_episodes: int = 100,
    continuous: bool = False,
    render: bool = False,
    seed: int = 1337,
    output_json: str | None = None,
) -> Dict[str, Any]:
    print(f"=== Evaluating Model: {model_path} ===")
    print(f"Episodes: {n_episodes} | Render: {render} | Seed: {seed}")

    model = PPO.load(model_path)
    render_mode = "human" if render else None

    # Evaluate strictly against true environment dynamics (no reward shaping bias during test)
    env = make_rocket_env(
        env_id="LunarLander-v3",
        continuous=continuous,
        render_mode=render_mode,
        use_reward_shaping=False,
        seed=seed,
    )

    rewards: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    crashes: List[bool] = []
    main_engine_usages: List[float] = []
    side_engine_usages: List[float] = []
    final_x_positions: List[float] = []
    final_speeds: List[float] = []

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        ep_reward = 0.0
        steps = 0
        main_fires = 0
        side_fires = 0

        while True:
            action, _states = model.predict(obs, deterministic=True)
            if isinstance(action, (int, np.integer)):
                if action == 2:
                    main_fires += 1
                elif action in (1, 3):
                    side_fires += 1

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps += 1

            if terminated or truncated:
                final_x = float(abs(obs[0]))
                final_speed = float(np.sqrt(obs[2] ** 2 + obs[3] ** 2))
                is_success = bool(info.get("is_success", False))
                is_crash = bool(info.get("is_crash", False))

                rewards.append(ep_reward)
                lengths.append(steps)
                successes.append(is_success)
                crashes.append(is_crash)
                main_engine_usages.append(main_fires / max(1, steps))
                side_engine_usages.append(side_fires / max(1, steps))
                final_x_positions.append(final_x)
                final_speeds.append(final_speed)
                break

    env.close()

    metrics = {
        "model_path": str(model_path),
        "n_episodes": n_episodes,
        "success_rate_percent": float(np.mean(successes) * 100),
        "crash_rate_percent": float(np.mean(crashes) * 100),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_main_engine_usage": float(np.mean(main_engine_usages)),
        "mean_side_engine_usage": float(np.mean(side_engine_usages)),
        "mean_final_distance_to_center": float(np.mean(final_x_positions)),
        "mean_touchdown_speed": float(np.mean(final_speeds)),
    }

    print("\n--- Evaluation Summary ---")
    print(f"Success Rate:            {metrics['success_rate_percent']:.1f}%")
    print(f"Crash Rate:              {metrics['crash_rate_percent']:.1f}%")
    print(f"Mean Reward:             {metrics['mean_reward']:.2f} +/- {metrics['std_reward']:.2f}")
    print(f"Mean Episode Length:     {metrics['mean_episode_length']:.1f} steps")
    print(f"Main Thruster Usage:     {metrics['mean_main_engine_usage']*100:.1f}% of frames")
    print(f"Side Thrusters Usage:    {metrics['mean_side_engine_usage']*100:.1f}% of frames")
    print(f"Mean Distance to Center: {metrics['mean_final_distance_to_center']:.3f} units")
    print(f"Mean Touchdown Speed:    {metrics['mean_touchdown_speed']:.3f} units/s")

    if output_json:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved evaluation metrics to: {output_json}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Rocket Landing Agent")
    parser.add_argument("--model", type=str, required=True, help="Path to .zip model")
    parser.add_argument("--episodes", type=int, default=100, help="Number of test episodes")
    parser.add_argument("--render", action="store_true", help="Render window")
    parser.add_argument("--seed", type=int, default=1337, help="Evaluation seed")
    parser.add_argument("--output", type=str, default=None, help="Path to output JSON")

    args = parser.parse_args()
    evaluate_agent(
        model_path=args.model,
        n_episodes=args.episodes,
        render=args.render,
        seed=args.seed,
        output_json=args.output,
    )


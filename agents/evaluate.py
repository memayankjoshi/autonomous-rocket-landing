"""Evaluation suite for trained Rocket Landing agents."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from stable_baselines3 import PPO

from environment.lunar_lander import make_rocket_env


def evaluate_agent(
    model_path: str,
    n_episodes: int = 100,
    continuous: bool = False,
    render: bool = False,
    seed: int = 1337,
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate an agent strictly using original unshaped LunarLander-v3.

    Measures:
    - Success rate (%), crash rate (%), and timeout rate (%)
    - Separate touchdown speed for successful landings
    - Separate impact speed for crashes
    - True environment reward as consistent baseline
    """
    print(f"=== Evaluating Model: {model_path} ===")
    print(f"Episodes: {n_episodes} | Render: {render} | Seed: {seed}")

    model = PPO.load(model_path)
    render_mode = "human" if render else None

    # Always evaluate strictly against clean unshaped LunarLander-v3
    env = make_rocket_env(
        env_id="LunarLander-v3",
        continuous=continuous,
        render_mode=render_mode,
        use_reward_shaping=False,
        shaping_mode="none",
        seed=seed,
    )

    rewards: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    crashes: List[bool] = []
    hard_crashes: List[bool] = []
    timeouts: List[bool] = []
    touchdown_speeds: List[float] = []
    impact_speeds: List[float] = []
    main_engine_usages: List[float] = []
    side_engine_usages: List[float] = []
    final_x_positions: List[float] = []

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        ep_reward = 0.0
        steps = 0

        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps += 1

            if terminated or truncated:
                final_x = float(abs(obs[0]))
                stats = info["episode_stats"]

                is_success = bool(info.get("is_success", False))
                is_crash = bool(info.get("is_crash", False))
                is_timeout = bool(info.get("is_timeout", False))

                rewards.append(ep_reward)
                lengths.append(steps)
                successes.append(is_success)
                crashes.append(is_crash)
                # The game itself ends a crash or fly-off with a -100 reward; is_crash is stricter.
                hard_crashes.append(bool(terminated and reward <= -100.0))
                timeouts.append(is_timeout)
                main_engine_usages.append(stats["main_engine_ratio"])
                side_engine_usages.append(stats["side_engine_ratio"])
                final_x_positions.append(final_x)

                if is_success:
                    touchdown_speeds.append(stats["touchdown_speed"])
                elif is_crash:
                    impact_speeds.append(stats["impact_speed"])

                break

    env.close()

    mean_touchdown = float(np.mean(touchdown_speeds)) if touchdown_speeds else None
    mean_impact = float(np.mean(impact_speeds)) if impact_speeds else None

    metrics: Dict[str, Any] = {
        "model_path": str(model_path),
        "n_episodes": n_episodes,
        "success_rate_percent": float(np.mean(successes) * 100),
        "crash_rate_percent": float(np.mean(crashes) * 100),
        "hard_crash_rate_percent": float(np.mean(hard_crashes) * 100),
        "timeout_rate_percent": float(np.mean(timeouts) * 100),
        "mean_original_reward": float(np.mean(rewards)),
        "std_original_reward": float(np.std(rewards)),
        "min_original_reward": float(np.min(rewards)),
        "max_original_reward": float(np.max(rewards)),
        "mean_touchdown_speed": mean_touchdown,
        "mean_impact_speed": mean_impact,
        "mean_episode_length": float(np.mean(lengths)),
        "mean_main_engine_usage": float(np.mean(main_engine_usages)),
        "mean_side_engine_usage": float(np.mean(side_engine_usages)),
        "mean_final_distance_to_center": float(np.mean(final_x_positions)),
    }

    touchdown_str = f"{mean_touchdown:.3f} units/s" if mean_touchdown is not None else "N/A"
    impact_str = f"{mean_impact:.3f} units/s" if mean_impact is not None else "N/A"

    print("\n--- Evaluation Summary ---")
    print(f"Success Rate:            {metrics['success_rate_percent']:.1f}%")
    print(f"Crash Rate:              {metrics['crash_rate_percent']:.1f}% (not a clean landing)")
    print(f"Hard Crash Rate:         {metrics['hard_crash_rate_percent']:.1f}% (game's -100 crash)")
    print(f"Timeout Rate:            {metrics['timeout_rate_percent']:.1f}%")
    print(f"Mean Original Reward:    {metrics['mean_original_reward']:.2f} +/- {metrics['std_original_reward']:.2f}")
    print(f"Mean Touchdown Speed:    {touchdown_str} (successful landings)")
    print(f"Mean Impact Speed:       {impact_str} (crashes)")
    print(f"Mean Episode Length:     {metrics['mean_episode_length']:.1f} steps")
    print(f"Main Thruster Usage:     {metrics['mean_main_engine_usage']*100:.1f}% of frames")
    print(f"Side Thrusters Usage:    {metrics['mean_side_engine_usage']*100:.1f}% of frames")
    print(f"Mean Distance to Center: {metrics['mean_final_distance_to_center']:.3f} units")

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

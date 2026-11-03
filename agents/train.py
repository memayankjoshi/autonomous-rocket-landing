"""Training pipeline for PPO Autonomous Rocket Landing."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Any, Dict
import yaml
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.lunar_lander import make_rocket_env
from agents.policy import build_policy_kwargs


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train(
    config_path: str = "configs/ppo_config.yaml",
    use_reward_shaping: bool = True,
    total_timesteps: int | None = None,
    seed: int | None = None,
    run_name: str | None = None,
    save_dir: str | None = None,
    logs_dir: str | None = None,
    progress_bar: bool = False,
) -> PPO:
    cfg = load_config(config_path)

    env_cfg = cfg.get("env", {})
    ppo_cfg = cfg.get("ppo", {})
    policy_cfg = cfg.get("policy", {})
    train_cfg = cfg.get("training", {})
    reward_cfg = cfg.get("reward_shaping", {})

    seed = seed if seed is not None else env_cfg.get("seed", 42)
    total_timesteps = (
        total_timesteps
        if total_timesteps is not None
        else train_cfg.get("total_timesteps", 300000)
    )

    mode_label = "shaped" if use_reward_shaping else "baseline"
    run_name = run_name or f"ppo_{mode_label}_seed{seed}"

    base_models_dir = Path(save_dir or train_cfg.get("models_dir", "models")) / run_name
    base_logs_dir = Path(logs_dir or train_cfg.get("logs_dir", "logs")) / run_name
    base_models_dir.mkdir(parents=True, exist_ok=True)
    base_logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Starting Training: {run_name} ===")
    print(f"Reward Shaping: {use_reward_shaping}")
    print(f"Total Timesteps: {total_timesteps}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Logs: {base_logs_dir}")
    print(f"Models: {base_models_dir}")

    # Build Training and Evaluation Environments
    def make_train_env():
        env = make_rocket_env(
            env_id=env_cfg.get("id", "LunarLander-v3"),
            continuous=env_cfg.get("continuous", False),
            use_reward_shaping=use_reward_shaping,
            reward_config=reward_cfg if use_reward_shaping else None,
            seed=seed,
        )
        return Monitor(env, filename=str(base_logs_dir / "train_monitor.csv"))

    def make_eval_env():
        # Evaluation is always evaluated against baseline criteria/unshaped outcome
        env = make_rocket_env(
            env_id=env_cfg.get("id", "LunarLander-v3"),
            continuous=env_cfg.get("continuous", False),
            use_reward_shaping=use_reward_shaping,
            reward_config=reward_cfg if use_reward_shaping else None,
            seed=seed + 1000,
        )
        return Monitor(env, filename=str(base_logs_dir / "eval_monitor.csv"))

    train_vec_env = DummyVecEnv([make_train_env])
    eval_vec_env = DummyVecEnv([make_eval_env])

    policy_kwargs = build_policy_kwargs(
        net_arch=policy_cfg.get("net_arch"),
        activation_fn=policy_cfg.get("activation_fn", "relu"),
    )

    eval_callback = EvalCallback(
        eval_vec_env,
        best_model_save_path=str(base_models_dir / "best_model"),
        log_path=str(base_logs_dir / "eval_results"),
        eval_freq=train_cfg.get("eval_freq", 10000),
        n_eval_episodes=train_cfg.get("n_eval_episodes", 20),
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=train_cfg.get("save_freq", 50000),
        save_path=str(base_models_dir / "checkpoints"),
        name_prefix="ppo_checkpoint",
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_vec_env,
        learning_rate=ppo_cfg.get("learning_rate", 3e-4),
        n_steps=ppo_cfg.get("n_steps", 1024),
        batch_size=ppo_cfg.get("batch_size", 64),
        n_epochs=ppo_cfg.get("n_epochs", 10),
        gamma=ppo_cfg.get("gamma", 0.999),
        gae_lambda=ppo_cfg.get("gae_lambda", 0.98),
        clip_range=ppo_cfg.get("clip_range", 0.2),
        ent_coef=ppo_cfg.get("ent_coef", 0.01),
        vf_coef=ppo_cfg.get("vf_coef", 0.5),
        max_grad_norm=ppo_cfg.get("max_grad_norm", 0.5),
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(base_logs_dir / "tensorboard"),
        verbose=1,
        seed=seed,
    )

    # Save active config snapshot
    with open(base_models_dir / "config_used.yaml", "w") as f:
        yaml.dump(cfg, f)

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, checkpoint_callback],
            progress_bar=progress_bar,
        )
    finally:
        final_model_path = base_models_dir / "final_model.zip"
        model.save(str(final_model_path))
        print(f"Final model saved to: {final_model_path}")
        train_vec_env.close()
        eval_vec_env.close()

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on Rocket Landing")
    parser.add_argument("--config", type=str, default="configs/ppo_config.yaml", help="Path to YAML config")
    parser.add_argument("--baseline", action="store_true", help="Run baseline without reward shaping")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--name", type=str, default=None, help="Custom run name")
    parser.add_argument("--save-dir", type=str, default=None, help="Custom model save directory")
    parser.add_argument("--logs-dir", type=str, default=None, help="Custom logs directory")

    args = parser.parse_args()
    use_shaping = not args.baseline

    train(
        config_path=args.config,
        use_reward_shaping=use_shaping,
        total_timesteps=args.timesteps,
        seed=args.seed,
        run_name=args.name,
        save_dir=args.save_dir,
        logs_dir=args.logs_dir,
    )

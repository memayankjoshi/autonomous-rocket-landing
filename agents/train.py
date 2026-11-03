"""Training pipeline for PPO Autonomous Rocket Landing."""

from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List
import yaml
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.lunar_lander import make_rocket_env
from agents.policy import build_policy_kwargs


class RewardComponentsLoggingCallback(BaseCallback):
    """Custom callback to log individual reward components and outcomes independently."""

    def __init__(self, log_freq: int = 1024, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.step_count = 0
        self.component_accum: Dict[str, List[float]] = defaultdict(list)
        self.outcome_accum: Dict[str, List[float]] = defaultdict(list)

    def _on_step(self) -> bool:
        self.step_count += 1
        infos = self.locals.get("infos", [])
        for info in infos:
            components = info.get("reward_components")
            if components and isinstance(components, dict):
                for k, v in components.items():
                    self.component_accum[k].append(float(v))

            if "is_success" in info and ("is_crash" in info):
                # Episode terminated or truncated
                self.outcome_accum["success"].append(1.0 if info["is_success"] else 0.0)
                self.outcome_accum["crash"].append(1.0 if info["is_crash"] else 0.0)
                self.outcome_accum["timeout"].append(1.0 if info.get("is_timeout", False) else 0.0)

        if self.step_count % self.log_freq == 0:
            for k, vals in self.component_accum.items():
                if vals:
                    self.logger.record(f"reward_components/{k}", float(sum(vals) / len(vals)))
            self.component_accum.clear()

            for k, vals in self.outcome_accum.items():
                if vals:
                    self.logger.record(f"training_outcomes/{k}_rate", float(sum(vals) / len(vals)))
            self.outcome_accum.clear()

        return True


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train(
    config_path: str = "configs/ppo_config.yaml",
    shaping_mode: str = "additive",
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
    reward_cfg = dict(cfg.get("reward_shaping", {}))

    # Allow CLI override for shaping mode
    if shaping_mode:
        reward_cfg["mode"] = shaping_mode
    mode = reward_cfg.get("mode", "additive").lower()
    if not reward_cfg.get("enabled", True):
        mode = "none"

    seed = seed if seed is not None else env_cfg.get("seed", 42)
    total_timesteps = (
        total_timesteps
        if total_timesteps is not None
        else train_cfg.get("total_timesteps", 300000)
    )

    run_name = run_name or f"ppo_{mode}_seed{seed}"
    base_models_dir = Path(save_dir or train_cfg.get("models_dir", "models")) / run_name
    base_logs_dir = Path(logs_dir or train_cfg.get("logs_dir", "logs")) / run_name
    base_models_dir.mkdir(parents=True, exist_ok=True)
    base_logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Starting Training: {run_name} ===")
    print(f"Shaping Mode:    {mode}")
    print(f"Total Timesteps: {total_timesteps}")
    print(f"Device:          {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Logs:            {base_logs_dir}")
    print(f"Models:          {base_models_dir}")

    # Build Training Environment
    def make_train_env():
        env = make_rocket_env(
            env_id=env_cfg.get("id", "LunarLander-v3"),
            continuous=env_cfg.get("continuous", False),
            use_reward_shaping=(mode != "none"),
            shaping_mode=mode,
            reward_config=reward_cfg,
            seed=seed,
        )
        return Monitor(env, filename=str(base_logs_dir / "train_monitor.csv"))

    # Build Evaluation Environment: ALWAYS clean LunarLander-v3 with unshaped original rewards
    def make_eval_env():
        env = make_rocket_env(
            env_id=env_cfg.get("id", "LunarLander-v3"),
            continuous=env_cfg.get("continuous", False),
            use_reward_shaping=False,  # Strictly unshaped original environment
            shaping_mode="none",
            reward_config=None,
            seed=seed + 1000,
        )
        return Monitor(env, filename=str(base_logs_dir / "eval_monitor.csv"))

    train_vec_env = DummyVecEnv([make_train_env])
    eval_vec_env = DummyVecEnv([make_eval_env])

    policy_kwargs = build_policy_kwargs(
        net_arch=policy_cfg.get("net_arch"),
        activation_fn=policy_cfg.get("activation_fn", "relu"),
    )

    # EvalCallback selects best checkpoint based on consistent ground-truth LunarLander-v3 return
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

    logging_callback = RewardComponentsLoggingCallback(
        log_freq=ppo_cfg.get("n_steps", 1024),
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
    cfg_snapshot = dict(cfg)
    cfg_snapshot["reward_shaping"]["mode"] = mode
    with open(base_models_dir / "config_used.yaml", "w") as f:
        yaml.dump(cfg_snapshot, f)

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, checkpoint_callback, logging_callback],
            progress_bar=progress_bar,
            log_interval=train_cfg.get("log_interval", 10),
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
    parser.add_argument(
        "--mode",
        type=str,
        default="additive",
        choices=["additive", "custom", "none", "baseline"],
        help="Reward shaping mode: additive, custom, or none/baseline",
    )
    parser.add_argument("--baseline", action="store_true", help="Shortcut for --mode none")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--name", type=str, default=None, help="Custom run name")
    parser.add_argument("--save-dir", type=str, default=None, help="Custom model save directory")
    parser.add_argument("--logs-dir", type=str, default=None, help="Custom logs directory")
    parser.add_argument("--progress-bar", action="store_true", help="Show training progress bar")

    args = parser.parse_args()
    selected_mode = "none" if args.baseline or args.mode == "baseline" else args.mode

    train(
        config_path=args.config,
        shaping_mode=selected_mode,
        total_timesteps=args.timesteps,
        seed=args.seed,
        run_name=args.name,
        save_dir=args.save_dir,
        logs_dir=args.logs_dir,
        progress_bar=args.progress_bar,
    )

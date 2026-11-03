"""Environment creation utilities for rocket landing tasks."""

from __future__ import annotations
from typing import Any, Callable, Dict, Optional
import gymnasium as gym
from environment.reward_shaping import RocketRewardShapingWrapper


class OutcomeTrackingWrapper(gym.Wrapper):
    """Wrapper that tracks episode outcome stats (success, crash, total fuel used)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.episode_original_reward = 0.0
        self.episode_length = 0
        self.main_engine_count = 0
        self.side_engine_count = 0

    def reset(self, **kwargs):
        self.episode_original_reward = 0.0
        self.episode_length = 0
        self.main_engine_count = 0
        self.side_engine_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_length += 1

        # Track original reward if available, else reward
        orig_reward = info.get("original_reward", reward)
        self.episode_original_reward += orig_reward

        # Track thruster firings
        if isinstance(action, (int, int)):
            if action == 2:
                self.main_engine_count += 1
            elif action in (1, 3):
                self.side_engine_count += 1

        if terminated or truncated:
            left_leg = bool(obs[6])
            right_leg = bool(obs[7])
            vx, vy = obs[2], obs[3]
            speed = float((vx**2 + vy**2) ** 0.5)
            tilt = float(abs(obs[4]))

            # Outcome flags if not already set by reward wrapper
            if "is_success" not in info:
                info["is_success"] = bool(
                    terminated and left_leg and right_leg and speed < 0.35 and tilt < 0.2
                )
            if "is_crash" not in info:
                info["is_crash"] = bool(
                    terminated and (orig_reward <= -100 or speed > 1.0 or tilt > 0.5)
                )

            info["episode_stats"] = {
                "episode_length": self.episode_length,
                "original_reward": self.episode_original_reward,
                "main_engine_ratio": self.main_engine_count / max(1, self.episode_length),
                "side_engine_ratio": self.side_engine_count / max(1, self.episode_length),
                "is_success": info["is_success"],
                "is_crash": info["is_crash"],
            }

        return obs, reward, terminated, truncated, info


def make_rocket_env(
    env_id: str = "LunarLander-v3",
    continuous: bool = False,
    render_mode: Optional[str] = None,
    use_reward_shaping: bool = True,
    reward_config: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> gym.Env:
    """Create a configured LunarLander rocket environment.

    Args:
        env_id: Gymnasium environment ID
        continuous: If True, uses continuous 2D action space
        render_mode: "human", "rgb_array", or None
        use_reward_shaping: Whether to wrap with RocketRewardShapingWrapper
        reward_config: Dictionary of reward hyperparameters
        seed: Random seed
    """
    env = gym.make(
        env_id,
        continuous=continuous,
        render_mode=render_mode,
    )

    if use_reward_shaping:
        env = RocketRewardShapingWrapper(env, config=reward_config)

    env = OutcomeTrackingWrapper(env)

    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)

    return env


def make_env_thunk(
    env_id: str = "LunarLander-v3",
    continuous: bool = False,
    use_reward_shaping: bool = True,
    reward_config: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> Callable[[], gym.Env]:
    """Return a zero-argument callable that generates a configured environment."""
    def _init():
        return make_rocket_env(
            env_id=env_id,
            continuous=continuous,
            render_mode=None,
            use_reward_shaping=use_reward_shaping,
            reward_config=reward_config,
            seed=seed,
        )
    return _init


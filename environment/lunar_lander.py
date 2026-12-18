"""Environment creation utilities for rocket landing tasks."""

from __future__ import annotations
from typing import Any, Callable, Dict, Optional
import gymnasium as gym
import numpy as np

from environment.reward_shaping import RocketRewardShapingWrapper, classify_outcome


class OutcomeTrackingWrapper(gym.Wrapper):
    """Wrapper that tracks episode outcome stats (success, crash, timeout, speeds, fuel)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.episode_original_reward = 0.0
        self.episode_length = 0
        self.main_engine_count = 0
        self.side_engine_count = 0
        self.prev_speed = 0.0
        self.contact_speed = None

    def reset(self, **kwargs):
        self.episode_original_reward = 0.0
        self.episode_length = 0
        self.main_engine_count = 0
        self.side_engine_count = 0
        obs, info = self.env.reset(**kwargs)
        self.prev_speed = float(np.hypot(obs[2], obs[3]))
        self.contact_speed = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_length += 1

        # Track true original environment reward
        orig_reward = info.get("original_reward", reward)
        self.episode_original_reward += orig_reward

        # Track thruster firings (SB3 predict returns a 0-d array, not an int)
        if np.size(action) == 1:
            a = int(np.asarray(action).item())
            if a == 2:
                self.main_engine_count += 1
            elif a in (1, 3):
                self.side_engine_count += 1

        # The terminal state is at rest (landing) or post-collision (crash), so its
        # speed is ~0. Measure speed at first leg contact and just before impact instead.
        impact_speed = self.prev_speed
        self.prev_speed = float(np.hypot(obs[2], obs[3]))
        if self.contact_speed is None and (obs[6] or obs[7]):
            self.contact_speed = impact_speed

        if terminated or truncated:
            # Classify outcome if not already classified by RocketRewardShapingWrapper
            if "is_success" not in info or "is_crash" not in info or "is_timeout" not in info:
                is_success, is_crash, is_timeout = classify_outcome(
                    obs=obs,
                    terminated=terminated,
                    truncated=truncated,
                    original_reward=orig_reward,
                )
                info["is_success"] = is_success
                info["is_crash"] = is_crash
                info["is_timeout"] = is_timeout
            else:
                is_success = info["is_success"]
                is_crash = info["is_crash"]
                is_timeout = info["is_timeout"]

            speed = self.prev_speed
            info["speed"] = speed
            touchdown = self.contact_speed if self.contact_speed is not None else impact_speed

            if is_success:
                info["touchdown_speed"] = touchdown
            elif is_crash:
                info["impact_speed"] = impact_speed

            info["episode_stats"] = {
                "episode_length": self.episode_length,
                "original_reward": self.episode_original_reward,
                "main_engine_ratio": self.main_engine_count / max(1, self.episode_length),
                "side_engine_ratio": self.side_engine_count / max(1, self.episode_length),
                "is_success": is_success,
                "is_crash": is_crash,
                "is_timeout": is_timeout,
                "final_speed": speed,
                "touchdown_speed": touchdown if is_success else None,
                "impact_speed": impact_speed if is_crash else None,
            }

        return obs, reward, terminated, truncated, info


def make_rocket_env(
    env_id: str = "LunarLander-v3",
    continuous: bool = False,
    render_mode: Optional[str] = None,
    use_reward_shaping: bool = True,
    shaping_mode: str = "additive",
    reward_config: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> gym.Env:
    """Create a configured LunarLander rocket environment.

    Args:
        env_id: Gymnasium environment ID
        continuous: If True, uses continuous action space
        render_mode: "human", "rgb_array", or None
        use_reward_shaping: Whether to apply reward shaping wrapper
        shaping_mode: "additive", "custom", or "none"
        reward_config: Dictionary of reward shaping terms and weights
        seed: Random seed
    """
    env = gym.make(
        env_id,
        continuous=continuous,
        render_mode=render_mode,
    )

    if use_reward_shaping:
        cfg = dict(reward_config or {})
        if "mode" not in cfg:
            cfg["mode"] = shaping_mode
        cfg["enabled"] = True
        env = RocketRewardShapingWrapper(env, config=cfg)
    elif reward_config and reward_config.get("enabled", False):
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
    shaping_mode: str = "additive",
    reward_config: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> Callable[[], gym.Env]:
    """Return a zero-argument callable generating a configured environment."""
    def _init():
        return make_rocket_env(
            env_id=env_id,
            continuous=continuous,
            render_mode=None,
            use_reward_shaping=use_reward_shaping,
            shaping_mode=shaping_mode,
            reward_config=reward_config,
            seed=seed,
        )
    return _init

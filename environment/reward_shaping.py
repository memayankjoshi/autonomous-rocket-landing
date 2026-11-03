"""Reward shaping wrappers and outcome classification for rocket landing."""

from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
import gymnasium as gym


def classify_outcome(
    obs: np.ndarray,
    terminated: bool,
    truncated: bool,
    original_reward: float = 0.0,
    speed_threshold: float = 0.35,
    tilt_threshold: float = 0.2,
) -> Tuple[bool, bool, bool]:
    """Classify episode termination into (is_success, is_crash, is_timeout).

    Args:
        obs: State vector [x, y, vx, vy, theta, omega, left_leg, right_leg]
        terminated: Whether the episode reached physical termination
        truncated: Whether the episode reached time limit
        original_reward: Base environment reward at termination
        speed_threshold: Maximum speed magnitude for safe touchdown
        tilt_threshold: Maximum tilt angle (radians) for safe touchdown

    Returns:
        Tuple of (is_success, is_crash, is_timeout)
    """
    if not (terminated or truncated):
        return False, False, False

    if terminated:
        left_leg = bool(obs[6])
        right_leg = bool(obs[7])
        vx, vy = float(obs[2]), float(obs[3])
        speed = float(np.sqrt(vx**2 + vy**2))
        tilt = float(abs(obs[4]))

        is_success = bool(
            left_leg
            and right_leg
            and speed <= speed_threshold
            and tilt <= tilt_threshold
            and original_reward > -100.0
        )
        is_crash = not is_success
        is_timeout = False
        return is_success, is_crash, is_timeout

    # Truncated without physics termination
    return False, False, True


class RocketRewardShapingWrapper(gym.RewardWrapper):
    """Reward wrapper supporting:

    1. 'additive': Base Gymnasium reward + configurable shaping terms
    2. 'custom': Fully custom replacement reward formulation
    3. 'none': Pass-through unshaped original reward
    """

    def __init__(
        self,
        env: gym.Env,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(env)
        self.config = config or {}

        # Shaping mode selection: "additive", "custom", or "none"
        if not self.config.get("enabled", True):
            self.mode = "none"
        else:
            self.mode = str(self.config.get("mode", "additive")).lower()

        # Configurable reward terms
        self.position_weight = float(self.config.get("position_weight", 1.0))
        self.velocity_weight = float(self.config.get("velocity_weight", 1.0))
        self.vertical_speed_target = float(self.config.get("vertical_speed_target", 0.2))
        self.tilt_penalty_scale = float(self.config.get("tilt_penalty_scale", 1.5))
        self.angular_velocity_weight = float(self.config.get("angular_velocity_weight", 0.5))
        self.fuel_penalty_weight = float(self.config.get("fuel_penalty_weight", 0.5))
        self.smoothness_penalty = float(self.config.get("smoothness_penalty", 0.1))
        self.touchdown_bonus = float(self.config.get("touchdown_bonus", 50.0))
        self.crash_penalty = float(self.config.get("crash_penalty", -50.0))

        self.last_action: Optional[int] = None
        self.last_obs: Optional[np.ndarray] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        self.last_action = None
        return obs, info

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)

        shaped_reward, components = self.compute_shaped_reward(
            obs=obs,
            action=action,
            original_reward=original_reward,
            terminated=terminated,
            truncated=truncated,
        )

        # Outcome classification
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=terminated,
            truncated=truncated,
            original_reward=original_reward,
        )

        speed = float(np.sqrt(obs[2] ** 2 + obs[3] ** 2))

        info["original_reward"] = float(original_reward)
        info["shaped_reward"] = float(shaped_reward)
        info["reward_components"] = components
        info["is_success"] = is_success
        info["is_crash"] = is_crash
        info["is_timeout"] = is_timeout
        info["speed"] = speed

        if is_success:
            info["touchdown_speed"] = speed
        elif is_crash:
            info["impact_speed"] = speed

        self.last_obs = obs
        self.last_action = action

        return obs, shaped_reward, terminated, truncated, info

    def compute_shaped_reward(
        self,
        obs: np.ndarray,
        action: int | np.ndarray,
        original_reward: float,
        terminated: bool,
        truncated: bool,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute the shaped reward according to the configured mode."""
        if self.mode == "none":
            components = {
                "base_reward": float(original_reward),
                "total_shaping": 0.0,
                "total_reward": float(original_reward),
            }
            return float(original_reward), components

        x, y, vx, vy, theta, omega, left_leg, right_leg = obs
        dist_x = abs(x)
        dist_y = max(0.0, y)

        # 1. Distance penalty to target (0, 0)
        dist_penalty = -self.position_weight * (dist_x * 1.5 + dist_y * 0.5)

        # 2. Vertical and lateral velocity management using configurable vertical_speed_target
        target_vy = -max(self.vertical_speed_target, 2.0 * self.vertical_speed_target * dist_y)
        vy_error = abs(vy - target_vy)
        vel_penalty = -self.velocity_weight * (abs(vx) * 1.2 + vy_error * 0.8)

        # 3. Altitude-dependent tilt penalty (stronger as altitude decreases)
        altitude_factor = 1.0 + (1.0 / (dist_y + 0.1))
        tilt_penalty = -self.tilt_penalty_scale * altitude_factor * (theta ** 2)

        # 4. Angular velocity damping
        spin_penalty = -self.angular_velocity_weight * (omega ** 2)

        # 5. Fuel penalty
        fuel_cost = 0.0
        if isinstance(action, (int, np.integer)):
            if action == 2:  # Main engine
                fuel_cost = -0.05 * self.fuel_penalty_weight
            elif action in (1, 3):  # Side thrusters
                fuel_cost = -0.01 * self.fuel_penalty_weight

        # 6. Smoothness penalty
        smooth_cost = 0.0
        if self.last_action is not None and action != self.last_action and action != 0:
            smooth_cost = -0.02 * self.smoothness_penalty

        # 7. Ground contact bonus (custom mode)
        legs_bonus = 0.0
        if left_leg and right_leg:
            legs_bonus = 5.0
        elif left_leg or right_leg:
            legs_bonus = 2.0

        # 8. Terminal bonuses / penalties
        terminal_bonus = 0.0
        terminal_penalty = 0.0
        if terminated:
            is_success, is_crash, _ = classify_outcome(
                obs=obs,
                terminated=terminated,
                truncated=truncated,
                original_reward=original_reward,
            )
            if is_success:
                terminal_bonus = self.touchdown_bonus
            elif is_crash:
                terminal_penalty = self.crash_penalty

        components = {
            "base_reward": float(original_reward),
            "dist_penalty": float(dist_penalty),
            "vel_penalty": float(vel_penalty),
            "tilt_penalty": float(tilt_penalty),
            "spin_penalty": float(spin_penalty),
            "fuel_penalty": float(fuel_cost),
            "smoothness_penalty": float(smooth_cost),
            "legs_bonus": float(legs_bonus),
            "terminal_bonus": float(terminal_bonus),
            "terminal_penalty": float(terminal_penalty),
        }

        if self.mode == "additive":
            # Additive mode: Keep Gymnasium original_reward and add additional shaping terms
            additional_terms = (
                tilt_penalty
                + vel_penalty
                + spin_penalty
                + fuel_cost
                + smooth_cost
                + terminal_bonus
                + terminal_penalty
            )
            total_reward = original_reward + additional_terms
            components["total_shaping"] = float(additional_terms)
            components["total_reward"] = float(total_reward)
            return float(total_reward), components

        elif self.mode == "custom":
            # Custom replacement mode
            custom_terms = (
                dist_penalty
                + vel_penalty
                + tilt_penalty
                + spin_penalty
                + fuel_cost
                + smooth_cost
                + legs_bonus
                + terminal_bonus
                + terminal_penalty
            )
            components["total_shaping"] = float(custom_terms)
            components["total_reward"] = float(custom_terms)
            return float(custom_terms), components

        else:
            components["total_shaping"] = 0.0
            components["total_reward"] = float(original_reward)
            return float(original_reward), components

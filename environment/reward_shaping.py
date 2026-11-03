"""Custom reward shaping wrappers for Lunar Lander rocket landing."""

from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np
import gymnasium as gym


class RocketRewardShapingWrapper(gym.RewardWrapper):
    """Gymnasium RewardWrapper that shapes the reward signal to encourage:

    - Upright orientation especially as altitude decreases
    - Controlled terminal descent velocity (soft touchdown)
    - Minimizing horizontal drift toward landing pad (x = 0)
    - Angular stabilization (damping oscillations)
    - Fuel conservation
    """

    def __init__(
        self,
        env: gym.Env,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(env)
        self.config = config or {}
        self.position_weight = float(self.config.get("position_weight", 1.0))
        self.velocity_weight = float(self.config.get("velocity_weight", 1.0))
        self.tilt_penalty_scale = float(self.config.get("tilt_penalty_scale", 1.5))
        self.angular_velocity_weight = float(self.config.get("angular_velocity_weight", 0.5))
        self.fuel_penalty_weight = float(self.config.get("fuel_penalty_weight", 0.5))
        self.smoothness_penalty = float(self.config.get("smoothness_penalty", 0.1))
        self.touchdown_bonus = float(self.config.get("touchdown_bonus", 100.0))
        self.crash_penalty = float(self.config.get("crash_penalty", -100.0))

        self.last_action: Optional[int] = None
        self.last_obs: Optional[np.ndarray] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        self.last_action = None
        return obs, info

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)
        
        # Calculate custom shaped reward
        shaped_reward, reward_breakdown = self.compute_shaped_reward(
            obs=obs,
            action=action,
            original_reward=original_reward,
            terminated=terminated,
            truncated=truncated,
        )

        info["original_reward"] = original_reward
        info["shaped_reward"] = shaped_reward
        info["reward_breakdown"] = reward_breakdown

        # Landing outcome evaluation
        left_leg = bool(obs[6])
        right_leg = bool(obs[7])
        vx, vy = obs[2], obs[3]
        speed = np.sqrt(vx**2 + vy**2)
        tilt = abs(obs[4])

        is_success = False
        is_crash = False

        if terminated:
            if left_leg and right_leg and speed < 0.35 and tilt < 0.2:
                is_success = True
            elif original_reward <= -100 or speed > 1.0 or tilt > 0.5:
                is_crash = True

        info["is_success"] = is_success
        info["is_crash"] = is_crash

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
    ) -> tuple[float, Dict[str, float]]:
        """Compute the shaped reward given the state, action, and outcome."""
        x, y, vx, vy, theta, omega, left_leg, right_leg = obs

        # 1. Distance penalty to target pad at (0, 0)
        dist_x = abs(x)
        dist_y = max(0.0, y)
        dist_penalty = -self.position_weight * (dist_x * 1.5 + dist_y * 0.5)

        # 2. Velocity management: penalize high speed, encourage slow descent near ground
        # Target descent rate proportional to altitude: v_target ~ -0.4 * y
        target_vy = -max(0.1, 0.4 * dist_y)
        vy_error = abs(vy - target_vy)
        vel_penalty = -self.velocity_weight * (abs(vx) * 1.2 + vy_error * 0.8)

        # 3. Altitude-dependent tilt penalty
        # Tighter upright constraint as rocket gets closer to ground
        altitude_factor = 1.0 + (1.0 / (dist_y + 0.1))
        tilt_penalty = -self.tilt_penalty_scale * altitude_factor * (theta ** 2)

        # 4. Angular velocity damping (prevent spinning)
        spin_penalty = -self.angular_velocity_weight * (omega ** 2)

        # 5. Fuel penalty
        fuel_cost = 0.0
        if isinstance(action, (int, np.integer)):
            if action == 2:  # Main engine
                fuel_cost = -0.05 * self.fuel_penalty_weight
            elif action in (1, 3):  # Side thrusters
                fuel_cost = -0.01 * self.fuel_penalty_weight

        # 6. Action smoothness penalty (penalize thruster chattering)
        smooth_cost = 0.0
        if self.last_action is not None and action != self.last_action and action != 0:
            smooth_cost = -0.02 * self.smoothness_penalty

        # 7. Ground contact bonus
        legs_bonus = 0.0
        if left_leg and right_leg:
            legs_bonus = 5.0
        elif left_leg or right_leg:
            legs_bonus = 2.0

        # 8. Terminal outcome handling
        terminal_reward = 0.0
        if terminated:
            speed = np.sqrt(vx**2 + vy**2)
            if left_leg and right_leg and speed < 0.35 and abs(theta) < 0.2:
                # Clean, soft landing
                terminal_reward = self.touchdown_bonus
            elif original_reward <= -100:
                terminal_reward = self.crash_penalty

        total_shaped = (
            dist_penalty
            + vel_penalty
            + tilt_penalty
            + spin_penalty
            + fuel_cost
            + smooth_cost
            + legs_bonus
            + terminal_reward
        )

        breakdown = {
            "dist_penalty": float(dist_penalty),
            "vel_penalty": float(vel_penalty),
            "tilt_penalty": float(tilt_penalty),
            "spin_penalty": float(spin_penalty),
            "fuel_cost": float(fuel_cost),
            "smooth_cost": float(smooth_cost),
            "legs_bonus": float(legs_bonus),
            "terminal_reward": float(terminal_reward),
        }

        return float(total_shaped), breakdown

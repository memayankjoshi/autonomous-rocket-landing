"""Unit tests for reward shaping calculations and altitude-dependent terms."""

import unittest
import numpy as np
import gymnasium as gym

from environment.reward_shaping import RocketRewardShapingWrapper


class DummyEnv(gym.Env):
    """Minimal dummy environment for unit testing wrapper mechanics."""

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(4)
        self.current_obs = np.zeros(8, dtype=np.float32)

    def reset(self, **kwargs):
        self.current_obs = np.zeros(8, dtype=np.float32)
        return self.current_obs.copy(), {}

    def step(self, action):
        return self.current_obs.copy(), 0.0, False, False, {}


class TestRewardShaping(unittest.TestCase):

    def setUp(self):
        self.base_env = DummyEnv()

    def test_reward_at_different_altitudes(self):
        """Tilt penalty must be substantially harsher at low altitude than at high altitude."""
        wrapper = RocketRewardShapingWrapper(
            self.base_env,
            config={
                "mode": "additive",
                "tilt_penalty_scale": 2.0,
                "vertical_speed_target": 0.2,
            },
        )

        fixed_tilt = 0.2  # radians (~11.5 degrees)

        # High altitude: y = 1.4
        obs_high = np.array([0.0, 1.4, 0.0, -0.2, fixed_tilt, 0.0, 0.0, 0.0])
        _, comp_high = wrapper.compute_shaped_reward(
            obs=obs_high, action=0, original_reward=0.0, terminated=False, truncated=False
        )

        # Low altitude: y = 0.05
        obs_low = np.array([0.0, 0.05, 0.0, -0.2, fixed_tilt, 0.0, 0.0, 0.0])
        _, comp_low = wrapper.compute_shaped_reward(
            obs=obs_low, action=0, original_reward=0.0, terminated=False, truncated=False
        )

        tilt_high = abs(comp_high["tilt_penalty"])
        tilt_low = abs(comp_low["tilt_penalty"])

        self.assertGreater(
            tilt_low,
            tilt_high * 3.0,
            f"Low-altitude tilt penalty ({tilt_low}) should be > 3x high-altitude penalty ({tilt_high})",
        )

    def test_terminal_landing_bonus(self):
        """Successful touchdown must award the configured touchdown bonus."""
        touchdown_bonus = 75.0
        wrapper = RocketRewardShapingWrapper(
            self.base_env,
            config={
                "mode": "additive",
                "touchdown_bonus": touchdown_bonus,
            },
        )

        # Clean landing state: y=0, speed near 0, upright, both legs touching
        clean_obs = np.array([0.0, 0.0, 0.01, -0.05, 0.02, 0.0, 1.0, 1.0])
        total_rew, comp = wrapper.compute_shaped_reward(
            obs=clean_obs,
            action=0,
            original_reward=100.0,
            terminated=True,
            truncated=False,
        )

        self.assertEqual(comp["terminal_bonus"], touchdown_bonus)
        self.assertEqual(comp["terminal_penalty"], 0.0)
        self.assertGreaterEqual(total_rew, 100.0 + touchdown_bonus - 1.0)

    def test_crash_penalty(self):
        """Crash condition must apply the configured negative crash penalty."""
        crash_penalty = -80.0
        wrapper = RocketRewardShapingWrapper(
            self.base_env,
            config={
                "mode": "additive",
                "crash_penalty": crash_penalty,
            },
        )

        # Crash state: severe tilt, high velocity, no legs touching, terminated
        crash_obs = np.array([0.5, 0.0, 1.2, -1.8, 0.9, 0.5, 0.0, 0.0])
        _, comp = wrapper.compute_shaped_reward(
            obs=crash_obs,
            action=0,
            original_reward=-100.0,
            terminated=True,
            truncated=False,
        )

        self.assertEqual(comp["terminal_penalty"], crash_penalty)
        self.assertEqual(comp["terminal_bonus"], 0.0)

    def test_fuel_penalty(self):
        """Main engine fire (action 2) must incur more fuel penalty than side engines (1, 3) or idle (0)."""
        wrapper = RocketRewardShapingWrapper(
            self.base_env,
            config={"mode": "additive", "fuel_penalty_weight": 1.0},
        )

        obs = np.array([0.0, 1.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0])

        _, comp_idle = wrapper.compute_shaped_reward(obs, action=0, original_reward=0.0, terminated=False, truncated=False)
        _, comp_side1 = wrapper.compute_shaped_reward(obs, action=1, original_reward=0.0, terminated=False, truncated=False)
        _, comp_main = wrapper.compute_shaped_reward(obs, action=2, original_reward=0.0, terminated=False, truncated=False)
        _, comp_side2 = wrapper.compute_shaped_reward(obs, action=3, original_reward=0.0, terminated=False, truncated=False)

        self.assertEqual(comp_idle["fuel_penalty"], 0.0)
        self.assertLess(comp_side1["fuel_penalty"], 0.0)
        self.assertLess(comp_side2["fuel_penalty"], 0.0)
        self.assertLess(comp_main["fuel_penalty"], comp_side1["fuel_penalty"])

    def test_reward_behavior_at_ground_level(self):
        """At y = 0.0, calculation must be stable without divide-by-zero, and legs bonus applied."""
        wrapper = RocketRewardShapingWrapper(
            self.base_env,
            config={
                "mode": "custom",
                "vertical_speed_target": 0.25,
            },
        )

        # Ground level with both legs contact
        ground_obs = np.array([0.0, 0.0, 0.0, -0.25, 0.0, 0.0, 1.0, 1.0])
        total_rew, comp = wrapper.compute_shaped_reward(
            obs=ground_obs, action=0, original_reward=0.0, terminated=False, truncated=False
        )

        self.assertTrue(np.isfinite(total_rew))
        self.assertEqual(comp["legs_bonus"], 5.0)
        self.assertTrue(np.isfinite(comp["tilt_penalty"]))
        # Target vy error should be near 0 since vy = -0.25 matches target
        self.assertAlmostEqual(comp["vel_penalty"], 0.0, places=2)

    def test_vertical_speed_target_configurable(self):
        """Configuring different vertical_speed_target values changes the velocity penalty."""
        cfg1 = {"mode": "additive", "vertical_speed_target": 0.1, "velocity_weight": 2.0}
        cfg2 = {"mode": "additive", "vertical_speed_target": 0.5, "velocity_weight": 2.0}

        w1 = RocketRewardShapingWrapper(self.base_env, config=cfg1)
        w2 = RocketRewardShapingWrapper(self.base_env, config=cfg2)

        # Lander descending at vy = -0.5 at ground level (dist_y = 0)
        obs = np.array([0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0])

        _, comp1 = w1.compute_shaped_reward(obs, action=0, original_reward=0.0, terminated=False, truncated=False)
        _, comp2 = w2.compute_shaped_reward(obs, action=0, original_reward=0.0, terminated=False, truncated=False)

        # In w2, target_vy is -0.5, so vy_error is 0.0
        # In w1, target_vy is -0.1, so vy_error is |-0.5 - (-0.1)| = 0.4
        self.assertAlmostEqual(comp2["vel_penalty"], 0.0, places=2)
        self.assertLess(comp1["vel_penalty"], -0.5)

    def test_shaping_modes(self):
        """Verify additive vs custom vs none modes."""
        cfg = {"vertical_speed_target": 0.2}
        w_none = RocketRewardShapingWrapper(self.base_env, config={**cfg, "mode": "none"})
        w_add = RocketRewardShapingWrapper(self.base_env, config={**cfg, "mode": "additive"})
        w_cust = RocketRewardShapingWrapper(self.base_env, config={**cfg, "mode": "custom"})

        obs = np.array([0.2, 0.8, 0.1, -0.4, 0.1, 0.05, 0.0, 0.0])
        orig_rew = 15.0

        r_none, c_none = w_none.compute_shaped_reward(obs, 2, orig_rew, False, False)
        r_add, c_add = w_add.compute_shaped_reward(obs, 2, orig_rew, False, False)
        r_cust, c_cust = w_cust.compute_shaped_reward(obs, 2, orig_rew, False, False)

        # None mode is pure pass-through
        self.assertEqual(r_none, orig_rew)
        self.assertEqual(c_none["total_shaping"], 0.0)

        # Additive mode is original + shaping
        self.assertAlmostEqual(r_add, orig_rew + c_add["total_shaping"], places=5)

        # Custom mode replaces original reward completely
        self.assertAlmostEqual(r_cust, c_cust["total_shaping"], places=5)
        self.assertNotEqual(r_cust, orig_rew)


if __name__ == "__main__":
    unittest.main()


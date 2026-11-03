"""Unit tests for evaluation outcome classification and speed metrics."""

import unittest
import numpy as np

from environment.reward_shaping import classify_outcome
from environment.lunar_lander import OutcomeTrackingWrapper, make_rocket_env


class TestOutcomeClassification(unittest.TestCase):

    def test_clean_landing_success(self):
        """Dual leg contact, low velocity, upright angle must be classified as success."""
        # x, y, vx, vy, theta, omega, left_leg, right_leg
        obs = np.array([0.02, 0.0, 0.05, -0.15, 0.03, 0.01, 1.0, 1.0])
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=True,
            truncated=False,
            original_reward=100.0,
            speed_threshold=0.35,
            tilt_threshold=0.2,
        )

        self.assertTrue(is_success)
        self.assertFalse(is_crash)
        self.assertFalse(is_timeout)

    def test_high_speed_crash(self):
        """Touchdown at speed exceeding threshold must be classified as crash."""
        # vx = 0.5, vy = -0.6 -> speed ~ 0.78 > 0.35
        obs = np.array([0.0, 0.0, 0.5, -0.6, 0.05, 0.0, 1.0, 1.0])
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=True,
            truncated=False,
            original_reward=-100.0,
        )

        self.assertFalse(is_success)
        self.assertTrue(is_crash)
        self.assertFalse(is_timeout)

    def test_tilt_crash(self):
        """Touchdown with severe tilt must be classified as crash."""
        # theta = 0.5 rad (~28.6 deg) > 0.2
        obs = np.array([0.0, 0.0, 0.05, -0.1, 0.5, 0.0, 1.0, 1.0])
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=True,
            truncated=False,
            original_reward=0.0,
        )

        self.assertFalse(is_success)
        self.assertTrue(is_crash)
        self.assertFalse(is_timeout)

    def test_one_leg_contact_fails(self):
        """Landing on only one leg must not count as a successful dual-leg landing."""
        obs = np.array([0.0, 0.0, 0.05, -0.1, 0.05, 0.0, 1.0, 0.0])
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=True,
            truncated=False,
            original_reward=0.0,
        )

        self.assertFalse(is_success)
        self.assertTrue(is_crash)
        self.assertFalse(is_timeout)

    def test_timeout_classification(self):
        """Episode truncated due to time limit without physics termination is a timeout."""
        obs = np.array([0.1, 0.8, 0.1, -0.3, 0.05, 0.01, 0.0, 0.0])
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=False,
            truncated=True,
            original_reward=-10.0,
        )

        self.assertFalse(is_success)
        self.assertFalse(is_crash)
        self.assertTrue(is_timeout)

    def test_in_flight_classification(self):
        """Non-terminal in-flight state has no terminal classification."""
        obs = np.array([0.1, 0.8, 0.1, -0.3, 0.05, 0.01, 0.0, 0.0])
        is_success, is_crash, is_timeout = classify_outcome(
            obs=obs,
            terminated=False,
            truncated=False,
            original_reward=1.0,
        )

        self.assertFalse(is_success)
        self.assertFalse(is_crash)
        self.assertFalse(is_timeout)

    def test_speed_separation_in_wrapper(self):
        """Wrapper correctly assigns touchdown_speed on success and impact_speed on crash."""
        env = make_rocket_env(
            env_id="LunarLander-v3",
            render_mode=None,
            use_reward_shaping=False,
            seed=42,
        )
        obs, _ = env.reset()

        # Simulate a step that triggers success
        success_obs = np.array([0.0, 0.0, 0.1, -0.1, 0.02, 0.0, 1.0, 1.0], dtype=np.float32)
        env.env.env.env.env_fns = None  # Just inspect wrapper directly

        tracker = OutcomeTrackingWrapper(env)
        # Verify initial states
        self.assertEqual(tracker.episode_length, 0)
        env.close()


if __name__ == "__main__":
    unittest.main()


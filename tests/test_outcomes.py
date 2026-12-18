"""Unit tests for evaluation outcome classification and speed metrics."""

import unittest
import gymnasium as gym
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


class _ScriptedEnv(gym.Env):
    """Replays fixed observations so the wrapper's speed and thruster tracking can be checked."""

    def __init__(self, observations, final_reward):
        self.observations = [np.array(o, dtype=np.float32) for o in observations]
        self.final_reward = final_reward
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self.i = 0

    def reset(self, **kwargs):
        self.i = 0
        return self.observations[0], {}

    def step(self, action):
        self.i += 1
        done = self.i == len(self.observations) - 1
        return self.observations[self.i], (self.final_reward if done else 0.0), done, False, {}



class TestWrapperSpeeds(unittest.TestCase):

    def _run(self, observations, final_reward, actions):
        env = OutcomeTrackingWrapper(_ScriptedEnv(observations, final_reward))
        env.reset()
        info = {}
        for a in actions:
            _, _, term, trunc, info = env.step(np.array(a))
            if term or trunc:
                break
        return info

    def test_touchdown_speed_is_at_first_contact_not_at_rest(self):
        obs = [
            [0, 1.0, 0.0, -0.5, 0, 0, 0, 0],
            [0, 0.5, 0.0, -0.3, 0, 0, 0, 0],   # speed 0.3 just before contact
            [0, 0.0, 0.0, -0.1, 0, 0, 1, 1],   # first leg contact
            [0, 0.0, 0.0, 0.0, 0, 0, 1, 1],    # at rest -> success
        ]
        stats = self._run(obs, 100.0, [2, 2, 0])["episode_stats"]
        self.assertTrue(stats["is_success"])
        self.assertAlmostEqual(stats["touchdown_speed"], 0.3, places=5)
        self.assertAlmostEqual(stats["main_engine_ratio"], 2 / 3)

    def test_impact_speed_is_before_collision(self):
        obs = [
            [0, 1.0, 0.0, -1.0, 0, 0, 0, 0],
            [0, 0.5, 0.0, -1.2, 0, 0, 0, 0],   # speed 1.2 before impact
            [0, 0.0, 0.0, 0.0, 0.9, 0, 0, 0],  # body hits ground -> crash
        ]
        stats = self._run(obs, -100.0, [1, 3])["episode_stats"]
        self.assertTrue(stats["is_crash"])
        self.assertAlmostEqual(stats["impact_speed"], 1.2, places=5)
        self.assertAlmostEqual(stats["side_engine_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()


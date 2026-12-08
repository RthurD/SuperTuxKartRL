"""Contract and reward-exploit regressions without launching native game processes."""
from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kartrl.env import ACTIONS, KartWrapper, OBS_DIM, ai_action_to_index, obs_to_vector
from kartrl import config as C


def observation():
    return dict(center_path=np.zeros(3), center_path_distance=[0], front=[0, 0, 1],
                velocity=np.zeros(3), max_steer_angle=[1], skeed_factor=[0], energy=[0],
                paths_start=(), paths_end=(), paths_width=(), paths_distance=(),
                items_position=(), items_type=(), jumping=0, phase=0, powerup_type=0,
                action=dict(steer=[-.7], drift=0))


class FakeGame(gym.Env):
    observation_space = gym.spaces.Dict({})
    action_space = gym.spaces.Dict({})
    current_track = "lighthouse"

    def __init__(self, distances=(), finish=False, truncated=False):
        self.distances = list(distances)
        self.finish = finish
        self.truncated = truncated

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i, self.distance = 0, 0
        return observation(), {"distance": 0}

    def step(self, action):
        self.last_action = action
        distance = self.distances[self.i] if self.i < len(self.distances) else self.distance
        reward = (distance - self.distance) * .1 - .1 + 10 * self.finish
        self.i += 1
        self.distance = distance
        return observation(), reward, self.finish, self.truncated, {"distance": distance}


class EnvironmentTests(unittest.TestCase):
    def env(self, distances=(), **kwargs):
        return KartWrapper(FakeGame(distances), normalize=False, **kwargs)

    def test_observation_padding_sorting_and_finiteness(self):
        obs = observation()
        obs['velocity'][0] = np.nan
        obs['items_position'] = ([100, 0, 0], [1, 0, 0])
        obs['items_type'] = (1, 2)
        vec = obs_to_vector(obs)
        self.assertEqual(vec.shape, (152,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.isfinite(vec).all())
        self.assertEqual(vec[85], 1)  # first item is the nearest
        self.assertEqual(vec[90], 1)  # its type is 2
        np.testing.assert_array_equal(vec[13:85], 0)

    def test_seven_actions_and_labels(self):
        env = self.env()
        env.reset()
        for index, (_, steer, drift) in enumerate(ACTIONS):
            env.step(index)
            self.assertEqual(env.env.last_action['steer'][0], steer)
            self.assertEqual(env.env.last_action['drift'], drift)
            self.assertEqual(ai_action_to_index(dict(steer=[steer], drift=drift)), index)
        for invalid in (-1, 7, 1.5, '1'):
            with self.assertRaises(ValueError):
                env.step(invalid)

    def test_guard_cancels_both_wrap_directions_without_losing_real_progress(self):
        env = self.env([3, 1003, 1006, 6, 9], reward_mode='default')
        env.reset()
        rewards, progress = [], []
        for _ in range(5):
            _, reward, _, _, info = env.step(0)
            rewards.append(reward)
            progress.append(info['progress_m'])
        np.testing.assert_allclose(rewards, [.2, -.1, .2, -.1, .2])
        np.testing.assert_allclose(progress, [3, 3, 6, 6, 9])

    def test_unguarded_ablation_retains_game_reward(self):
        env = self.env([1000], guard_progress=False, reward_mode='default')
        env.reset()
        self.assertAlmostEqual(env.step(0)[1], 99.9)

    def test_false_finish_cannot_earn_bonus(self):
        env = KartWrapper(FakeGame([1000], finish=True), normalize=False)
        env.reset()
        _, reward, terminated, truncated, info = env.step(0)
        self.assertAlmostEqual(reward, -.1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info['finished'])
        self.assertTrue(np.isnan(info['lap_time_s']))

    def test_real_finish_and_time_limit(self):
        for finish, timeout in ((True, False), (False, True)):
            env = KartWrapper(FakeGame([3], finish=finish, truncated=timeout), normalize=False)
            env.reset()
            _, _, terminated, truncated, info = env.step(0)
            self.assertEqual((terminated, truncated), (finish, timeout))
            if finish:
                self.assertEqual(info['lap_time_s'], C.STEP_SECONDS)

    def test_stuck_shaping_and_reset(self):
        env = self.env()
        env.reset()
        for _ in range(C.STUCK_STEPS):
            _, reward, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertTrue(info['stuck'])
        self.assertAlmostEqual(reward, -2.1)
        env.reset()
        self.assertFalse(env.step(0)[3])

    def test_normalization_validation_clipping_and_expert_info(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'stats.npz'
            np.savez(path, mean=np.full(OBS_DIM, -100), std=np.ones(OBS_DIM))
            env = KartWrapper(FakeGame(), obs_stats=path, use_ai=True)
            obs, info = env.reset()
            self.assertTrue(env.observation_space.contains(obs))
            np.testing.assert_array_equal(obs, 10)
            self.assertEqual(info['expert_action'], 3)
            np.savez(path, mean=np.zeros(OBS_DIM), std=np.zeros(OBS_DIM))
            with self.assertRaises(ValueError):
                KartWrapper(FakeGame(), obs_stats=path)

    def test_off_track_penalty(self):
        env = self.env([3])
        obs = observation()
        obs['center_path_distance'] = [-6]
        obs['paths_start'], obs['paths_end'] = ([0, 0, 0],), ([0, 0, 1],)
        obs['paths_width'], obs['paths_distance'] = ([10],), ([0, 1],)
        env.reset()
        env.env.step = lambda action: (obs, .2, False, False, {'distance': 3})
        self.assertAlmostEqual(env.step(0)[1], .1)


if __name__ == '__main__':
    unittest.main()

"""Verify demonstration alignment, seeded random actions, and resource cleanup."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np

spec = importlib.util.spec_from_file_location('collect_demos', Path(__file__).resolve().parents[1] / 'tools/collect_demos.py')
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class FakeCollectorEnv:
    def __init__(self, **kwargs):
        self.action_space = gym.spaces.Discrete(7)
        self.closed = False
        self.actions = []

    def reset(self, seed=None):
        self.i = 0
        return np.zeros(152, dtype=np.float32), {'expert_action': 2}

    def step(self, action):
        self.actions.append(action)
        self.i += 1
        return np.full(152, self.i, dtype=np.float32), 0., self.i == 2, False, {
            'expert_action': 4, 'finished': self.i == 2}

    def close(self):
        self.closed = True


class CollectionTests(unittest.TestCase):
    def test_labels_match_pre_step_observations_and_stats_include_random(self):
        created = []

        def factory(**kwargs):
            env = FakeCollectorEnv(**kwargs)
            created.append(env)
            return env

        with patch.object(collector, 'make_env', side_effect=factory):
            result = collector.collect(['lighthouse'], 2, 1, 7)
            repeat = collector.collect(['lighthouse'], 2, 1, 7)
        obs, acts, tracks, mean, std, episodes, extra = result
        np.testing.assert_array_equal(obs[:, 0], [0, 1, 0, 1])
        np.testing.assert_array_equal(acts, [2, 4, 2, 4])
        np.testing.assert_allclose(mean, .5)
        np.testing.assert_allclose(std, .5)
        self.assertEqual(tracks.tolist(), ['lighthouse'] * 4)
        self.assertEqual(extra, 2)
        self.assertEqual([e['seed'] for e in episodes], [7, 8, 1007])
        self.assertTrue(all(env.closed for env in created))
        self.assertEqual(created[1].actions, created[3].actions)
        np.testing.assert_array_equal(result[0], repeat[0])

    def test_closes_native_environment_on_failure(self):
        env = FakeCollectorEnv()
        with patch.object(collector, 'make_env', return_value=env), patch.object(env, 'step', side_effect=RuntimeError('native failure')):
            with self.assertRaisesRegex(RuntimeError, 'native failure'):
                collector.collect(['lighthouse'], 1, 0, 0)
        self.assertTrue(env.closed)


if __name__ == '__main__':
    unittest.main()

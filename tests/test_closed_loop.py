import tempfile
import unittest
from pathlib import Path

import numpy as np

from humanoid_il.evaluation.contract import check_contract
from humanoid_il.evaluation.rollout import RolloutMetrics


class TestClosedLoop(unittest.TestCase):
    def test_episode_and_reset_aware_action_deltas(self):
        m = RolloutMetrics(2, 1, .02, 100.)
        c = np.zeros((2, 3))
        v = np.array([[3., 4., 2.], [0., 0., 0.]])
        m.update([[0.], [10.]], [1., 2.], [False, False], [False, False], c, v)
        m.update([[2.], [14.]], [3., 4.], [True, False], [False, False], c, v)
        m.update([[1000.], [18.]], [5., 6.], [False, True], [False, True], c, v)
        s = m.summary()
        self.assertEqual(s['transitions'], 6)
        self.assertEqual(s['completed_episodes'], 2)
        self.assertEqual(s['timeout_count'], 1)
        self.assertEqual(s['premature_count'], 1)
        self.assertEqual(s['partial_episode_steps'], 1)
        self.assertEqual(s['action_limit_exceedances'], 1)
        self.assertEqual(s['max_raw_action'], 1000.)
        self.assertAlmostEqual(s['mean_completed_return'], 8.)
        self.assertAlmostEqual(s['mean_completed_length'], 2.5)
        self.assertAlmostEqual(s['raw_action_delta_rms'], np.sqrt((4+16+16)/3))
        self.assertAlmostEqual(s['planar_velocity_rmse'], np.sqrt(12.5))
        self.assertAlmostEqual(s['yaw_rate_rmse'], np.sqrt(2.))
        with tempfile.TemporaryDirectory() as tmp:
            m.save_csv(tmp)
            self.assertEqual(len((Path(tmp)/'episodes.csv').read_text().splitlines()), 3)
            self.assertEqual(len((Path(tmp)/'steps.csv').read_text().splitlines()), 4)

    def test_invalid_input_and_empty_summary(self):
        m = RolloutMetrics(1, 1, .02, 100.)
        self.assertIsNone(m.summary()['timeout_fraction_completed'])
        z = [[0., 0., 0.]]
        with self.assertRaises(ValueError):
            m.update([[0.]], [1.], [False], [True], z, z)
        with self.assertRaises(ValueError):
            m.update([[float('nan')]], [1.], [True], [True], z, z)
        self.assertEqual(m.summary()['steps'], 0)

    def test_runtime_contract(self):
        c = dict(task='g1_loco', obs_dim=1060, action_dim=2, history_length=10, policy_dt=.02,
                 observation_joint_names=['a', 'b'], action_joint_names=['b', 'a'], action_scale=.25)
        check_contract(c, c)
        for key, value in [('action_joint_names', ['a', 'b']), ('policy_dt', .01), ('history_length', 5), ('action_scale', .5)]:
            with self.assertRaises(ValueError):
                check_contract(c, dict(c, **{key: value}))


if __name__ == '__main__':
    unittest.main()

import unittest
import numpy as np
from humanoid_il.motion.playback import quaternion_order, from_wxyz, to_wxyz, rotation_error, match_bodies, fk_summary


class PlaybackTest(unittest.TestCase):
    def test_quaternion_order(self):
        self.assertEqual(quaternion_order([1, 0, 0, 0]), 'wxyz')
        self.assertEqual(quaternion_order([0, 0, 0, 1]), 'xyzw')
        with self.assertRaises(ValueError):
            quaternion_order([0, 1, 0, 0])
        q = np.array([0.5, 0.5, -0.5, 0.5])
        for order in ('wxyz', 'xyzw'):
            np.testing.assert_array_equal(to_wxyz(from_wxyz(q, order), order), q)
        self.assertAlmostEqual(rotation_error(q, -q), 0)
        self.assertAlmostEqual(rotation_error([1, 0, 0, 0], [0, 0, 0, 1]), np.pi)

    def test_quaternion_order_initialization_drift(self):
        q = np.array([1.6817708e-05, -6.0162615e-06, 1.8415705e-05, 1.0000000])
        self.assertEqual(quaternion_order(q), 'xyzw')
        self.assertEqual(quaternion_order(-q), 'xyzw')
        self.assertEqual(quaternion_order(q[[3, 0, 1, 2]]), 'wxyz')
        for invalid in ([0, 0, 0, 0], [0, 0, 0, 2], [0.01, 0, 0, np.sqrt(1-0.01**2)], [0, 0, np.nan, 1]):
            with self.assertRaises(ValueError):
                quaternion_order(invalid)

    def test_body_mapping(self):
        names = ['pelvis', 'torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link', 'left_wrist_roll_link', 'right_wrist_roll_link']
        target = names[::-1]+['extra']
        common, a, b = match_bodies(names, target)
        self.assertEqual(common, names[::-1])
        self.assertEqual(a, list(range(5, -1, -1)))
        self.assertEqual(b, list(range(6)))
        with self.assertRaises(ValueError):
            match_bodies(names, target[1:])

    def test_fk(self):
        a = np.zeros((2, 2, 3))
        b = a.copy()
        b[:, 0, 0] = 0.02
        r = fk_summary(a, b, ['a', 'b'])
        self.assertAlmostEqual(r['rmse_m'], 0.02/np.sqrt(2))
        self.assertAlmostEqual(r['max_m'], 0.02)
        self.assertAlmostEqual(r['per_body_rmse_m']['b'], 0)
        with self.assertRaises(ValueError):
            fk_summary(a, b[:, :1], ['a', 'b'])


if __name__ == '__main__':
    unittest.main()

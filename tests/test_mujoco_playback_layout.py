import unittest
from types import SimpleNamespace

import numpy as np

from humanoid_il.scripts.motion.play_mujoco import configuration_sequence, video_indices


class LayoutTest(unittest.TestCase):
    def test_video_indices(self):
        np.testing.assert_array_equal(video_indices(149, 50, 25), np.arange(0, 149, 2))
        np.testing.assert_array_equal(video_indices(4, 50, 25, 0.5), np.arange(4))
        np.testing.assert_array_equal(video_indices(8, 50, 25, 2), [0, 4])
        with self.assertRaises(ValueError):
            video_indices(0, 50, 25)

    def test_reordered_hinge_addresses_and_wxyz(self):
        names = [f'joint_{i}' for i in range(29)]
        model = SimpleNamespace(nq=36, nv=35, njnt=30, jnt_type=np.array([0]+[3]*29),
                                jnt_qposadr=np.array([0]+list(range(7, 36))), qpos0=np.zeros(36))
        mj = SimpleNamespace(mjtJoint=SimpleNamespace(mjJNT_FREE=0, mjJNT_HINGE=3),
                             mjtObj=SimpleNamespace(mjOBJ_JOINT=0), mj_id2name=lambda m, t, i: names[i-1])
        ref = dict(joint_names=names[::-1], joint_pos=np.arange(29)[None, ::-1],
                   root_pos_w=np.array([[1., 2., 3.]]), root_quat_wxyz=np.array([[1., 0., 0., 0.]]))
        qpos, root = configuration_sequence(ref, model, mj)
        self.assertEqual(root, 0)
        np.testing.assert_array_equal(qpos[0, :7], [1, 2, 3, 1, 0, 0, 0])
        np.testing.assert_array_equal(qpos[0, 7:], np.arange(29))


if __name__ == '__main__':
    unittest.main()

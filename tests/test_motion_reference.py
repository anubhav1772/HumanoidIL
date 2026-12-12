import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_il.motion.bvh import metadata
from humanoid_il.motion.reference import audit, load_reference, make_reference, reorder, resample


class MotionReferenceTest(unittest.TestCase):
    def test_resample_velocity_quaternion_and_roundtrip(self):
        t = np.arange(31)/30
        p = np.column_stack((t, np.zeros_like(t), np.ones_like(t)))
        quat = Rotation.from_rotvec(np.column_stack((0*t, 0*t, t))).as_quat()[:, [3, 0, 1, 2]]
        quat[1::2] *= -1
        joints = np.tile(t[:, None], (1, 29))
        names = [f'joint_{i}' for i in range(29)]
        ref = make_reference(p, quat, joints, names, 30, 50)
        self.assertEqual(ref['joint_pos'].shape, (51, 29))
        np.testing.assert_allclose(ref['root_lin_vel_w'], np.tile([1, 0, 0], (51, 1)), atol=1e-5)
        np.testing.assert_allclose(ref['root_ang_vel_w'], np.tile([0, 0, 1], (51, 1)), atol=1e-5)
        np.testing.assert_allclose(ref['joint_vel'], 1, atol=1e-5)
        self.assertTrue((np.sum(ref['root_quat_wxyz'][1:]*ref['root_quat_wxyz'][:-1], axis=1) > 0).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'motion.npz'
            np.savez_compressed(path, **ref)
            out = load_reference(path, names)
            self.assertEqual(audit(out, np.ones(29)*2)['velocity_violation_frames'], 0)
            self.assertGreater(audit(out, np.ones(29)*0.5)['velocity_violation_segments'], 0)
            self.assertGreater(audit(out, np.ones(29)*2, np.tile([0, 0.5], (29, 1)))['joint_limit_violation_frames'], 0)
            with self.assertRaises(ValueError):
                load_reference(path, names[::-1])
        with self.assertRaises(ValueError):
            resample(p, quat*2, joints, 30)

    def test_joint_mapping(self):
        names = ['b', 'a', 'c']
        np.testing.assert_array_equal(reorder([[2, 1, 3]], names, ['a', 'b', 'c']), [[1, 2, 3]])
        with self.assertRaises(ValueError):
            reorder([[2, 1, 3]], names, ['a', 'b', 'd'])

    def test_bvh_header(self):
        bvh = '''HIERARCHY
ROOT Hips {
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
JOINT Knee {
OFFSET 0 -40 0
CHANNELS 3 Zrotation Yrotation Xrotation
End Site { OFFSET 0 -40 0 }
}
}
MOTION
Frames: 31
Frame Time: 0.0333333333333333
'''
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'clip.bvh'
            p.write_text(bvh)
            m = metadata(p)
            self.assertEqual(m['names'], ['Hips', 'Knee'])
            self.assertEqual(m['parents'], [-1, 0])
            self.assertEqual(m['frames'], 31)
            self.assertAlmostEqual(m['fps'], 30)


if __name__ == '__main__':
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np

from humanoid_il.teleoperation.pose import PoseFrame
from humanoid_il.teleoperation.recording import PoseRecorder


def pose(timestamp=1):
    return PoseFrame(timestamp, np.zeros((33, 3)), np.ones((33, 3)), np.ones(33), np.ones(33))


class TestTeleoperationPose(unittest.TestCase):
    def test_contract(self):
        p = pose()
        self.assertEqual(p.world_xyz.shape, (33, 3))
        self.assertTrue(p.valid_joints().all())
        self.assertFalse(p.world_xyz.flags.writeable)

    def test_invalid_pose(self):
        with self.assertRaises(ValueError):
            PoseFrame(1, np.zeros((32, 3)), np.ones((33, 3)), np.ones(33), np.ones(33))

    def test_recording(self):
        r = PoseRecorder()
        r.append(1, pose(), 12.0)
        r.append(100000001, None, 14.0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'pose.npz'
            r.save(path)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data['detected'], [True, False])
                np.testing.assert_allclose(data['time_s'], [0, 0.1])
                self.assertTrue(np.isnan(data['world_xyz'][1]).all())
            with self.assertRaises(FileExistsError):
                r.save(path)

    def test_timestamp_validation(self):
        r = PoseRecorder()
        r.append(1, pose(), 10)
        with self.assertRaises(ValueError):
            r.append(1, None, 10)
        with self.assertRaises(ValueError):
            r.append(2, pose(3), 10)


if __name__ == '__main__':
    unittest.main()

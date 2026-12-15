import tempfile
import unittest
from pathlib import Path

import numpy as np

from humanoid_il.teleoperation.calibration import calibrate, neutral_basis, to_neutral
from humanoid_il.teleoperation.pose import LANDMARK_NAMES


def skeleton(tpose=False):
    p = np.zeros((33, 3))
    for s, ids in [(1, [11,13,15,17,19,21,23,25,27,29,31]), (-1, [12,14,16,18,20,22,24,26,28,30,32])]:
        p[ids] = [[0,s*.17,.5], [0,s*(.42 if tpose else .17),.5 if tpose else .25], [0,s*(.67 if tpose else .17),.5 if tpose else 0], [0,s*.17,0], [0,s*.17,0], [0,s*.17,0], [0,s*.12,0], [0,s*.12,-.4], [0,s*.12,-.8], [-.04,s*.12,-.84], [.1,s*.12,-.84]]
    return p


def write(path, p, missing=False):
    n = 10
    visibility = np.ones((n,33))
    if missing:
        visibility[:,27] = 0
    np.savez(path, schema_version=1, backend='mediapipe', landmark_names=LANDMARK_NAMES, world_xyz=np.repeat(p[None], n, axis=0), image_xyz=np.full((n,33,3), .5), visibility=visibility, presence=np.ones((n,33)), detected=np.ones(n, bool), timestamp_ns=np.arange(n, dtype=np.int64)*100_000_000)


class CalibrationTest(unittest.TestCase):
    def test_basis(self):
        p = skeleton()
        np.testing.assert_allclose(neutral_basis(p), np.eye(3))
        np.testing.assert_allclose(to_neutral(p + [3,4,5], np.eye(3)), p, atol=1e-12)

    def test_fixed_rotation(self):
        p = skeleton()
        r = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        rotated = p @ r.T
        np.testing.assert_allclose(to_neutral(rotated, neutral_basis(rotated).T), p, atol=1e-12)

    def test_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, t = Path(tmp)/'s.npz', Path(tmp)/'t.npz'
            write(s, skeleton()); write(t, skeleton(True))
            result = calibrate(s,t)
            self.assertAlmostEqual(result['bone_length_m']['left_upper_arm'], .25)
            self.assertAlmostEqual(result['arm_angles_deg']['tpose']['left'], 90)
            self.assertFalse(result['global_root_translation_available'])
            self.assertEqual(result['warnings'], [])

    def test_invalid_landmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, t = Path(tmp)/'s.npz', Path(tmp)/'t.npz'
            write(s, skeleton(), missing=True); write(t, skeleton(True))
            with self.assertRaisesRegex(ValueError, 'left_ankle'):
                calibrate(s,t)


if __name__ == '__main__':
    unittest.main()

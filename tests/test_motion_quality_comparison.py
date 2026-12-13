import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from humanoid_il.scripts.motion.compare_quality import check_signatures, digest, markdown, read_audit


class ComparisonTest(unittest.TestCase):
    def test_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / 'clip'
            clip.mkdir()
            ref = clip / 'reference.npz'
            np.savez(ref, root_pos_w=[[0, 0, 1], [0.02, 0, 1], [0.02, 0.02, 1], [0.04, 0.02, 1]], fps=50.)
            audit = root / 'audit'
            audit.mkdir()
            stance = np.zeros((3, 2, 4), dtype=bool)
            stance[1, 0, 0] = True
            stance[2, :, 0] = True
            np.savez(audit / 'quality.npz', stance_interval=stance, fps=50.)
            foot = dict(native_touch_fraction=0., min_clearance_m=.01, max_penetration_m=0.,
                        sliding_fraction_of_stance=None, slip_rms_m_s=None, slip_p95_m_s=None, slip_max_m_s=None)
            report = dict(schema='humanoidil_motion_quality_v1', reference='clip/reference.npz',
                          reference_sha256=digest(ref), model_sha256='test', mujoco_version='3.13.0',
                          fps=50., frames=4, ground_z_m=0., thresholds={'contact_height_m': .02},
                          feet={f'{side}_ankle_roll_link': foot for side in ('left', 'right')},
                          collision=dict(self_collision_frames=1, max_self_depth_above_threshold_m=.003, nonfoot_floor_frames=0),
                          joints=dict(violation_frames=0, max_segment_speed_rad_s=1., velocity_violation_segments=0, joints={}))
            (audit / 'quality.json').write_text(json.dumps(report))
            row, sig = read_audit(audit, root)
            self.assertAlmostEqual(row['speed'], 1.)
            self.assertAlmostEqual(row['no_support'], 1/3)
            self.assertAlmostEqual(row['single'], 1/3)
            self.assertAlmostEqual(row['double'], 1/3)
            self.assertEqual(row['collision_fraction'], .25)
            self.assertIn('N/A / N/A', markdown([row]))
            self.assertFalse(check_signatures([sig, sig]))
            self.assertTrue(check_signatures([sig, dict(sig, mujoco_version='3.17.0')]))
            report['reference_sha256'] = 'wrong'
            (audit / 'quality.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                read_audit(audit, root)


if __name__ == '__main__':
    unittest.main()

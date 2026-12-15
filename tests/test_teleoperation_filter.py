import unittest
import numpy as np

from humanoid_il.teleoperation.pose_filter import LandmarkFilter, FilteredSkeleton, filter_motion, report_motion, MISSING, MEASURED, HELD
from humanoid_il.teleoperation.skeleton import SEGMENT_NAMES
from test_teleoperation_skeleton import fixture


class FilterTest(unittest.TestCase):
    def test_timestamp_ema(self):
        p, _ = fixture(); f = LandmarkFilter(2., 0.)
        valid = np.ones(33, bool)
        f.step(p, valid, 0)
        new = p.copy(); new[15,0] = .2
        out, status, _ = f.step(new, valid, 50_000_000)
        self.assertAlmostEqual(out[15,0], .2*(1-np.exp(-2*np.pi*2*.05)))
        self.assertEqual(status[15], MEASURED)
        with self.assertRaises(ValueError):
            f.step(new, valid, 50_000_000)

    def test_hold_expiry_and_reacquire(self):
        p, _ = fixture(); f = LandmarkFilter(3., .15); mask = np.ones(33,bool)
        f.step(p,mask,0); mask[15] = False
        for t in (60_000_000, 120_000_000):
            out, status, age = f.step(p,mask,t)
            self.assertEqual(status[15], HELD)
            self.assertAlmostEqual(age[15], t*1e-9)
            np.testing.assert_allclose(out[15], p[15])
        out, status, _ = f.step(p,mask,180_000_000)
        self.assertEqual(status[15], MISSING); self.assertTrue(np.isnan(out[15]).all())
        mask[15] = True; p[15,0] = .3
        out, status, _ = f.step(p,mask,240_000_000)
        self.assertEqual(status[15], MEASURED); np.testing.assert_allclose(out[15], p[15])

    def test_start_missing_and_zero_hold(self):
        p, _ = fixture(); f = LandmarkFilter(3.,0.); mask = np.ones(33,bool); mask[15] = False
        self.assertEqual(f.step(p,mask,0)[1][15], MISSING)
        mask[15] = True; f.step(p,mask,60_000_000); mask[15] = False
        self.assertEqual(f.step(p,mask,120_000_000)[1][15], MISSING)

    def test_missing_hip_and_translation(self):
        p, _ = fixture(); f = LandmarkFilter(); mask = np.ones(33,bool)
        out, _, _ = f.step(p+[3,2,1],mask,0); np.testing.assert_allclose(out,p,atol=1e-12)
        mask[23] = False
        self.assertTrue((f.step(p,mask,60_000_000)[1] == HELD).all())
        self.assertTrue((f.step(p,mask,180_000_000)[1] == MISSING).all())

    def test_segment_dependency_and_raw_provenance(self):
        p, cal = fixture(); f = FilteredSkeleton(cal); mask = np.ones(33,bool)
        f.step(p,mask,0); mask[13] = False
        row = f.step(p,mask,60_000_000)
        for name in ('left_upper_arm','left_forearm'):
            self.assertEqual(row['segment_status'][SEGMENT_NAMES.index(name)], HELD)
        self.assertEqual(row['segment_status'][SEGMENT_NAMES.index('right_forearm')], MEASURED)
        self.assertFalse(row['raw_valid'][13]); self.assertTrue(np.isnan(row['raw_landmarks_m'][13]).all())
        self.assertTrue(row['corrected_valid'][13]); self.assertEqual(row['filtered_landmark_status'][13], HELD)
        row = f.step(p,mask,180_000_000)
        self.assertFalse(row['segment_valid'][SEGMENT_NAMES.index('left_forearm')])

    def test_noise_and_bone_lengths(self):
        p, cal = fixture(); rng = np.random.default_rng(3)
        xyz = p + rng.normal(0,.006,(120,33,3)); valid = np.ones((120,33),bool)
        stamps = np.arange(120,dtype=np.int64)*67_000_000
        arrays = filter_motion(xyz,valid,stamps,cal,cutoff_hz=1.5)
        report = report_motion(arrays,stamps,cal)
        self.assertEqual(report['available_complete_fraction'],1.)
        self.assertLess(max(report['corrected_bone_max_error_mm'].values()),1e-8)
        self.assertTrue(np.allclose(np.linalg.norm(arrays['segment_quat_wxyz'],axis=-1),1))
        for name in ('pelvis','left_forearm','right_shin'):
            r = report['segments'][name]
            self.assertLess(r['filtered_speed_p95_deg_s'],r['unfiltered_speed_p95_deg_s'])

    def test_causality(self):
        p, cal = fixture(); xyz = np.repeat(p[None],5,axis=0); valid = np.ones((5,33),bool)
        stamps = np.arange(5,dtype=np.int64)*67_000_000
        a = filter_motion(xyz,valid,stamps,cal); xyz[4,15,0] = .2
        b = filter_motion(xyz,valid,stamps,cal)
        np.testing.assert_allclose(a['corrected_landmarks_m'][:4],b['corrected_landmarks_m'][:4],equal_nan=True)


if __name__ == '__main__':
    unittest.main()

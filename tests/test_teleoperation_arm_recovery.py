import unittest
import numpy as np
from humanoid_il.teleoperation.arm_recovery import ArmRecovery, IDX, RECOVERED, LIMITED, matrix, recover_motion, recovery_report
from humanoid_il.teleoperation.pose_filter import FilteredSkeleton, filter_motion, MISSING, MEASURED
from test_teleoperation_skeleton import fixture


class ArmRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.p, self.cal = fixture()
        self.f = FilteredSkeleton(self.cal, cutoff_hz=100., max_hold_s=0.)
        self.r = ArmRecovery(self.cal, max_hold_s=.5, max_speed_deg_s=240.)
        self.mask = np.ones(33,bool)
        self.i = IDX['left_upper_arm']; self.j = IDX['left_forearm']; self.t = IDX['torso']

    def step(self, p, t):
        return self.r.step(self.f.step(p,self.mask,t),t)

    def test_parent_relative_hold(self):
        a=self.step(self.p,0)
        self.mask[13]=False
        rot=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        b=self.step(self.p@rot.T,100_000_000)
        self.assertEqual(b['segment_status'][self.i],RECOVERED)
        self.assertEqual(b['segment_status'][self.j],RECOVERED)
        for k,parent in [(self.i,self.t),(self.j,self.i)]:
            np.testing.assert_allclose(matrix(a['segment_quat_wxyz'][parent]).T@matrix(a['segment_quat_wxyz'][k]),matrix(b['segment_quat_wxyz'][parent]).T@matrix(b['segment_quat_wxyz'][k]),atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(b['corrected_landmarks_m'][13]-b['corrected_landmarks_m'][11]),self.cal['bone_length_m']['left_upper_arm'])

    def test_expiration_and_restart(self):
        self.step(self.p,0); self.mask[13]=False
        for t in range(100_000_000,600_000_000,100_000_000):
            self.assertEqual(self.step(self.p,t)['segment_status'][self.i],RECOVERED)
        b=self.step(self.p,600_000_000)
        self.assertEqual(b['segment_status'][self.i],MISSING); self.assertEqual(b['segment_status'][self.j],MISSING)
        self.assertTrue(np.isnan(b['corrected_landmarks_m'][13]).all())
        self.mask[13]=True; b=self.step(self.p,700_000_000)
        self.assertTrue(b['segment_restart'][self.i]); self.assertEqual(b['segment_status'][self.i],MEASURED)

    def test_reacquisition_rate_limit(self):
        a=self.step(self.p,0); self.mask[13]=False
        b=self.step(self.p,100_000_000); self.mask[13]=True
        p=self.p.copy(); p[13]=p[11]+[.25,0,0]; p[15]=p[13]+[.25,0,0]
        c=self.step(p,200_000_000)
        self.assertEqual(c['segment_status'][self.i],LIMITED)
        q1,q2=b['segment_quat_wxyz'][self.i],c['segment_quat_wxyz'][self.i]
        self.assertLessEqual(np.degrees(2*np.arccos(np.clip(abs(q1@q2),0,1))),24.00001)
        self.assertEqual(c['input_segment_status'][self.i],MEASURED)

    def test_start_missing(self):
        self.mask[13]=False; a=self.step(self.p,0)
        self.assertEqual(a['segment_status'][self.i],MISSING)
        self.assertEqual(a['segment_status'][self.j],MISSING)

    def test_no_clock_refresh_on_held_input(self):
        self.f=FilteredSkeleton(self.cal, max_hold_s=.15)
        self.step(self.p,0); self.mask[13]=False
        for t in range(100_000_000,600_000_000,100_000_000): self.step(self.p,t)
        self.assertEqual(self.step(self.p,600_000_000)['segment_status'][self.i],MISSING)

    def test_batch_bones_and_unchanged_legs(self):
        xyz=np.repeat(self.p[None],12,axis=0); masks=np.ones((12,33),bool); masks[2:6,13]=False
        stamps=np.arange(12,dtype=np.int64)*67_000_000
        before=filter_motion(xyz,masks,stamps,self.cal)
        after=recover_motion(before,stamps,self.cal)
        report=recovery_report(before,after,stamps,self.cal)
        self.assertGreater(report['after_complete'],report['before_complete'])
        self.assertLess(max(report['corrected_bone_max_error_mm'].values()),1e-8)
        np.testing.assert_array_equal(before['segment_quat_wxyz'][:,IDX['left_shin']],after['segment_quat_wxyz'][:,IDX['left_shin']])

if __name__=='__main__': unittest.main()

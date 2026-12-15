import unittest
import numpy as np

from humanoid_il.teleoperation.calibration import BONES
from humanoid_il.teleoperation.geometry import quat_wxyz, transport
from humanoid_il.teleoperation.pose import LANDMARK_NAMES
from humanoid_il.teleoperation.skeleton import SEGMENT_NAMES, SkeletonReconstructor, diagnostics, reconstruct


def fixture():
    p = np.zeros((33, 3))
    for sign, ids in [(1, [11,13,15,17,19,21,23,25,27,29,31]), (-1, [12,14,16,18,20,22,24,26,28,30,32])]:
        p[ids] = [[0,sign*.17,.5], [0,sign*.17,.25], [0,sign*.17,0], [0,sign*.17,-.05], [0,sign*.17,-.07], [0,sign*.16,-.04], [0,sign*.12,0], [0,sign*.12,-.4], [0,sign*.12,-.8], [-.04,sign*.12,-.84], [.1,sign*.12,-.84]]
    cal = dict(schema_version=1, backend='mediapipe', estimator_to_neutral_rotation=np.eye(3).tolist(),
               neutral_landmarks_m={LANDMARK_NAMES[i]: p[i].tolist() for i in range(11,33)},
               bone_length_m={name: np.linalg.norm(p[a]-p[b]) for name,(a,b) in BONES.items()})
    return p, cal


class SkeletonTest(unittest.TestCase):
    def test_neutral(self):
        p, cal = fixture()
        row = SkeletonReconstructor(cal).step(p, np.ones(33,bool))
        np.testing.assert_allclose(row['corrected_landmarks_m'][11:], p[11:], atol=1e-12)
        self.assertTrue(row['segment_valid'].all())
        np.testing.assert_allclose(np.linalg.norm(row['segment_quat_wxyz'], axis=-1), 1.)

    def test_fixed_lengths_under_distortion(self):
        p, cal = fixture()
        p[13] += [0,.1,.06]; p[15] += [.1,.1,.08]; p[31] += [.04,.01,0]
        arrays = reconstruct(np.stack([p,p]), np.ones((2,33),bool), cal)
        report = diagnostics(arrays, cal)
        for bone in report['bones'].values():
            self.assertLess(bone['corrected_length_max_error_mm'], 1e-8)
        self.assertGreater(report['bones']['left_upper_arm']['raw_length_mae_mm'], 1.)

    def test_missing_chain_and_recovery(self):
        p, cal = fixture(); solver = SkeletonReconstructor(cal)
        mask = np.ones(33,bool); mask[13] = False
        row = solver.step(p, mask)
        for name in ['left_upper_arm','left_forearm']:
            self.assertFalse(row['segment_valid'][SEGMENT_NAMES.index(name)])
        self.assertTrue(row['segment_valid'][SEGMENT_NAMES.index('right_upper_arm')])
        self.assertTrue(solver.step(p,np.ones(33,bool))['segment_valid'].all())
        mask[23] = False
        self.assertFalse(solver.step(p,mask)['segment_valid'].any())

    def test_rigid_turn_preserved(self):
        p, cal = fixture(); rot = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        row = SkeletonReconstructor(cal).step(p @ rot.T + [1,2,3], np.ones(33,bool))
        np.testing.assert_allclose(row['corrected_landmarks_m'][11:], (p @ rot.T)[11:], atol=1e-12)
        np.testing.assert_allclose(abs(row['segment_quat_wxyz'][0] @ quat_wxyz(rot)), 1.)

    def test_antiparallel_transport(self):
        r = transport(np.eye(3), [-1,0,0])
        np.testing.assert_allclose(r[:,0], [-1,0,0]); np.testing.assert_allclose(r.T@r,np.eye(3))
        self.assertAlmostEqual(np.linalg.det(r), 1.)
        self.assertAlmostEqual(np.linalg.norm(quat_wxyz(r)),1.)

    def test_quaternion_continuity(self):
        p, cal = fixture(); solver = SkeletonReconstructor(cal); q = []
        for angle in np.linspace(0, 2*np.pi, 100):
            r = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
            q.append(solver.step(p@r.T,np.ones(33,bool))['segment_quat_wxyz'])
        q = np.asarray(q)
        self.assertTrue((np.sum(q[1:]*q[:-1],axis=-1)>=0).all())


if __name__ == '__main__':
    unittest.main()

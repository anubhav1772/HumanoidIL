import unittest
import numpy as np
from test_teleoperation_skeleton import fixture
from humanoid_il.teleoperation.skeleton import reconstruct, SEGMENT_NAMES
from humanoid_il.teleoperation.gmr_adapter import TargetAdapter, ik_config, valid_intervals, BODY_NAMES
from humanoid_il.teleoperation.arm_recovery import matrix


def robot_fixture():
    p = {'pelvis': np.array([0.,0.,.8]), 'torso_link': np.array([0.,0.,.85])}
    for side, s in [('left',1),('right',-1)]:
        for name, point in [('shoulder_pitch_link',[0,s*.18,1.1]),('elbow_link',[0,s*.18,.9]),('wrist_yaw_link',[0,s*.18,.7]),('hip_pitch_link',[0,s*.10,.7]),('knee_link',[0,s*.10,.4]),('ankle_roll_link',[0,s*.10,.1])]:
            p[f'{side}_{name}'] = np.array(point)
    return p, {k:np.eye(3) for k in BODY_NAMES}


class AdapterTest(unittest.TestCase):
    def test_config(self):
        c = ik_config()
        self.assertEqual(set(c['human_scale_table']), set(c['ik_match_table1']))
        self.assertFalse(c['use_ik_match_table2'])
        self.assertEqual(c['ik_match_table1']['left_elbow_link'][2],0)
        self.assertEqual(c['ik_match_table1']['left_wrist_yaw_link'][2],0)

    def test_neutral_targets(self):
        p, cal = fixture(); rp, rr = robot_fixture()
        a = TargetAdapter(cal,rp,rr)
        row = reconstruct(p[None],np.ones((1,33),bool),cal)
        target = a.frame(row['corrected_landmarks_m'][0],row['segment_quat_wxyz'][0])
        for name, (pos,q) in target.items():
            np.testing.assert_allclose(pos,rp[name],atol=1e-12)
            np.testing.assert_allclose(matrix(q),np.eye(3),atol=1e-12)

    def test_turn(self):
        p, cal = fixture(); rp, rr = robot_fixture(); a = TargetAdapter(cal,rp,rr)
        r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        row=reconstruct((p@r.T)[None],np.ones((1,33),bool),cal)
        target=a.frame(row['corrected_landmarks_m'][0],row['segment_quat_wxyz'][0])
        for name,(pos,q) in target.items():
            np.testing.assert_allclose(pos,rp['pelvis']+r@(rp[name]-rp['pelvis']),atol=1e-12)
        np.testing.assert_allclose(matrix(target['pelvis'][1]),r,atol=1e-12)

    def test_intervals(self):
        p,cal=fixture(); n=10; a=reconstruct(np.repeat(p[None],n,axis=0),np.ones((n,33),bool),cal)
        a.update(timestamp_ns=np.arange(n,dtype=np.int64)*66_000_000,segment_names=SEGMENT_NAMES)
        a['segment_valid'][3,0]=False
        a['segment_restart']=np.zeros_like(a['segment_valid']); a['segment_restart'][7,1]=True
        clips, good=valid_intervals(a,2)
        self.assertEqual(clips,[(0,3),(4,7),(7,10)]); self.assertEqual(good.sum(),9)
        a['segment_status']=a['segment_valid'].astype(int); a['segment_status'][1,0]=3
        clips,_=valid_intervals(a,2,True); self.assertEqual(clips,[(4,7),(7,10)])

    def test_ankle_height(self):
        p,cal=fixture(); rp,rr=robot_fixture(); a=TargetAdapter(cal,rp,rr)
        p[25:29,0] += .15
        row=reconstruct(p[None],np.ones((1,33),bool),cal)
        target=a.frame(row['corrected_landmarks_m'][0],row['segment_quat_wxyz'][0])
        self.assertAlmostEqual(min(target[f'{s}_ankle_roll_link'][0][2] for s in ['left','right']),a.base_ankle_z)
        self.assertTrue(np.isfinite(target['pelvis'][0]).all())


if __name__ == '__main__':
    unittest.main()

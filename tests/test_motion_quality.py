import importlib.util
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_il.motion.quality import foot_metrics, penetration_pairs, summarize_feet


class TestQuality(unittest.TestCase):
    def setUp(self):
        self.c = np.zeros((4, 2, 4, 3))
        self.c[..., 2] = .005
        self.R = np.broadcast_to(np.eye(3), (4, 2, 4, 3, 3)).copy()
        self.r = np.full((2, 4), .005)

    def measure(self):
        return foot_metrics(self.c, self.R, self.r, 0, 50)

    def test_stationary_and_sliding(self):
        self.c[:, 0, :, 0] = np.arange(4)[:, None]*.004
        m = self.measure()
        np.testing.assert_allclose(m['clearance'], 0)
        self.assertTrue(m['stance_interval'].all())
        f = summarize_feet(m, 50)
        self.assertAlmostEqual(f[0]['slip_rms_m_s'], .2)
        self.assertEqual(f[0]['sliding_intervals'], 3)
        self.assertEqual(f[1]['slip_rms_m_s'], 0)

    def test_penetration_and_no_support(self):
        self.c[:, 0, :, 2] -= .01
        self.c[:, 1, :, 2] += .1
        f = summarize_feet(self.measure(), 50)
        self.assertAlmostEqual(f[0]['max_penetration_m'], .01)
        self.assertEqual(f[0]['penetration_frames'], 4)
        self.assertIsNone(f[1]['slip_rms_m_s'])
        self.assertIsNone(f[1]['sliding_fraction_of_stance'])

    def test_vertical_gate_and_same_probe(self):
        self.c[1, 0, :, 2] += .01
        m = self.measure()
        self.assertTrue(m['near_ground'][:, 0].all())
        self.assertFalse(m['stance_interval'][:2, 0].any())
        self.c[:, 1, :, 2] += .1
        self.c[::2, 1, 0, 2] -= .1
        self.c[1::2, 1, 1, 2] -= .1
        self.assertFalse(self.measure()['stance_interval'][:, 1].any())

    def test_rotating_surface_point(self):
        # Rotation about Y moves the initial lowest material point along X.
        theta = .2
        self.R[1, 0] = Rotation.from_rotvec([0, theta, 0]).as_matrix()
        m = self.measure()
        self.assertAlmostEqual(m['slip_speed'][0, 0, 0], .005*np.sin(theta)*50)
        # Translation cancels horizontal motion of that material point.
        self.c[1, 0, :, 0] = .005*np.sin(theta)
        self.assertAlmostEqual(self.measure()['slip_speed'][0, 0, 0], 0)

    def test_pair_deduplication_and_threshold(self):
        bodies = [0, 1, 1, 2, 3]
        contacts = [(0, 1, -.03), (0, 3, -.01), (3, 1, -.005), (2, 3, -.008), (1, 2, -.1), (3, 4, .01), (1, 4, -.001)]
        a, b = penetration_pairs(contacts, bodies, 0, {1, 2}, .002)
        self.assertEqual(a, {(1, 2): .008})
        self.assertEqual(b, {2: .01})

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            foot_metrics(self.c, self.R, self.r[:, :2], 0, 50)


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo not installed')
class TestNativeGeometry(unittest.TestCase):
    def test_sphere_plane(self):
        import mujoco as mj
        from humanoid_il.scripts.motion.audit_motion import probe_layout
        spheres = ''.join(f'<geom type="sphere" size=".005" pos="{x} {y} -.03"/>' for x in [-.05, .12] for y in [-.025, .025])
        xml = '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>'
        for name, y in [('left_ankle_roll_link', -.2), ('right_ankle_roll_link', .2)]:
            xml += f'<body name="{name}" pos="0 {y} .03"><freejoint/>{spheres}</body>'
        model = mj.MjModel.from_xml_string(xml+'</worldbody></mujoco>')
        data = mj.MjData(model)
        floor, probes = probe_layout(model, mj)
        mj.mj_fwdPosition(model, data)
        self.assertEqual(probes.shape, (2, 4))
        np.testing.assert_allclose(data.geom_xpos[probes, 2]-model.geom_size[probes, 0], -.005, atol=1e-12)
        self.assertGreater(data.ncon, 0)
        self.assertTrue(any(floor in (data.contact[k].geom1, data.contact[k].geom2) and data.contact[k].dist < 0 for k in range(data.ncon)))


if __name__ == '__main__':
    unittest.main()

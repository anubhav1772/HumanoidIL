import unittest
import numpy as np
from humanoid_il.scripts.motion.record_comparison import frame_indices, human_at, make_skeleton_panel, compose


class ComparisonTest(unittest.TestCase):
    def test_clock(self):
        idx = frame_indices(149, 50, 25)
        np.testing.assert_array_equal(idx, np.arange(0, 149, 2))
        self.assertEqual(len(frame_indices(149, 50, 25, .5)), 149)
        self.assertTrue(np.all(np.diff(frame_indices(149, 50, 60)) >= 0))

    def test_interpolation(self):
        pos = np.arange(18, dtype=float).reshape(3, 2, 3)
        np.testing.assert_allclose(human_at(pos, 30, 1/60), (pos[0]+pos[1])/2)
        np.testing.assert_array_equal(human_at(pos, 30, 1), pos[-1])

    def test_panel(self):
        p = np.array([[[0., 0., .9], [0., 0., 1.5]], [[0., 0., .9], [.5, 0., 1.3]]])
        render = make_skeleton_panel(p, np.array([-1, 0]), 320, 264)
        a, b = render(p[0]), render(p[1])
        self.assertEqual(a.shape, (264, 320, 3))
        self.assertGreater(np.abs(a.astype(float)-b).sum(), 0)
        self.assertEqual(compose(a, b, 0., 'Synthetic').shape, (360, 640, 3))


if __name__ == '__main__':
    unittest.main()

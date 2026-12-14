import unittest

import torch

from humanoid_il.motion.multi_motion_state import MultiMotionState
from humanoid_il.motion.tracking import observations, tracking_errors
import test_motion_library


class MultiMotionStateTests(unittest.TestCase):
    def setUp(self):
        # Use the existing synthetic, differently cropped and differently ordered bundles.
        self.fixture = test_motion_library.MotionLibraryTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.lib = self.fixture.library()
        self.origins = torch.tensor([[0., 0., 0.], [10., -3., .2], [-8., 4., .1], [20., 3., 0.]])
        self.cursor = MultiMotionState(self.lib, self.origins)
        self.ids = torch.arange(4)
        self.motions = torch.tensor([0, 1, 0, 1])
        self.starts = torch.tensor([2, 1, 5, 1])

    def reset(self):
        return self.cursor.reset(self.ids, self.motions, self.starts)

    def test_rsi_translation_and_reference_contract(self):
        actual = self.reset()
        raw = self.lib.lookup(self.motions, self.starts)
        torch.testing.assert_close(actual['pos'][:, :2], self.origins[:, :2])
        torch.testing.assert_close(actual['pos'][:, 2], raw['pos'][:, 2] + self.origins[:, 2])
        for key in ('joint_pos', 'joint_vel', 'vel', 'quat'):
            torch.testing.assert_close(actual[key], raw[key])
        torch.testing.assert_close(actual['bodies'] - actual['pos'][:, None], raw['bodies'] - raw['pos'][:, None])
        target = self.cursor.reference(self.cursor.next_observation_frames())
        obs = observations(actual, self.cursor.reference(), target, torch.zeros(4, 29), torch.ones(4))
        self.assertEqual(obs.shape, (4, 214))
        self.assertTrue(torch.isfinite(obs).all())
        for v in tracking_errors(actual, self.cursor.reference()).values():
            torch.testing.assert_close(v, torch.zeros_like(v))

    def test_partial_reset_isolation(self):
        self.reset()
        self.cursor.frame_ids += 2
        old = {k: getattr(self.cursor, k).clone() for k in ('motion_ids', 'frame_ids', 'start_frames', 'offset')}
        self.cursor.reset(torch.tensor([0, 3]), torch.tensor([1, 0]), torch.tensor([1, 3]))
        torch.testing.assert_close(self.cursor.motion_ids, torch.tensor([1, 1, 0, 0]))
        torch.testing.assert_close(self.cursor.frame_ids, torch.tensor([1, 3, 7, 3]))
        for key, value in old.items():
            torch.testing.assert_close(getattr(self.cursor, key)[1:3], value[1:3])

    def test_terminal_frame_and_no_cross_motion_lookahead(self):
        self.reset()
        for _ in range(4):
            target = self.cursor.reference(self.cursor.next_observation_frames())
            self.cursor.frame_ids += 1
            for key, value in target.items():
                torch.testing.assert_close(value, self.cursor.reference()[key])
        torch.testing.assert_close(self.cursor.frame_ids, torch.tensor([6, 5, 9, 5]))
        torch.testing.assert_close(self.cursor.next_observation_frames(), torch.tensor([7, 5, 9, 5]))
        # Reset one robot at the final frame; other clip cursors stay untouched.
        self.cursor.reset(torch.tensor([2]), torch.tensor([1]), torch.tensor([1]))
        torch.testing.assert_close(self.cursor.frame_ids, torch.tensor([6, 5, 1, 5]))

    def test_invalid_reset_is_atomic_for_cursor(self):
        self.reset()
        for motion, start in [(0, 6), (1, 2), (0, 1), (2, 2)]:
            with self.assertRaises((ValueError, IndexError)):
                self.cursor.reset(torch.tensor([0]), torch.tensor([motion]), torch.tensor([start]))
            torch.testing.assert_close(self.cursor.motion_ids, self.motions)
            torch.testing.assert_close(self.cursor.frame_ids, self.starts)
        with self.assertRaises(ValueError):
            self.cursor.reset(torch.tensor([1]), start_frames=torch.tensor([1]))
        with self.assertRaises(ValueError):
            self.cursor.reset(torch.tensor([1, 1]))

    def test_random_resets_valid_and_reproducible(self):
        g = torch.Generator().manual_seed(42)
        self.cursor.reset(self.ids, generator=g)
        first = (self.cursor.motion_ids.clone(), self.cursor.frame_ids.clone())
        g.manual_seed(42)
        self.cursor.reset(self.ids, generator=g)
        torch.testing.assert_close(self.cursor.motion_ids, first[0])
        torch.testing.assert_close(self.cursor.frame_ids, first[1])
        for _ in range(100):
            self.cursor.reset(self.ids, generator=g)
            m, k = self.cursor.motion_ids, self.cursor.frame_ids
            self.assertTrue(((k >= self.lib.starts[m]) & (k + 4 < self.lib.ends[m])).all())



if __name__ == '__main__':
    unittest.main()

import unittest

import torch

from humanoid_il.motion.tracking import (TRACK_BODIES, observations, orientation_error, quat_apply,
                                        reference_targets, relative_bodies, tracking_errors, tracking_reward, window_starts)


def state(n=3):
    return dict(pos=torch.zeros(n, 3), quat=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1), vel=torch.zeros(n, 6),
                joint_pos=torch.zeros(n, 29), joint_vel=torch.zeros(n, 29), bodies=torch.zeros(n, len(TRACK_BODIES), 3))


class TrackingTests(unittest.TestCase):
    def test_windows(self):
        for random in (True, False):
            starts = window_starts(10, 30, 8, 1000, 'cpu', random)
            self.assertTrue((starts >= 10).all() and (starts + 8 < 30).all())
        self.assertEqual(window_starts(0, 9, 8, 1, 'cpu').item(), 0)
        with self.assertRaises(ValueError):
            window_starts(0, 8, 8, 1, 'cpu')

    def test_residual_clamp(self):
        q = torch.tensor([[.8, -.8, 0.]])
        limits = torch.tensor([[[-1., 1.]]*3])
        result = reference_targets(q, torch.tensor([[4., -3., .5]]), .5, limits)
        torch.testing.assert_close(result, torch.tensor([[1., -1., .25]]))
        torch.testing.assert_close(reference_targets(q, torch.zeros_like(q), .5, limits), q)

    def test_rotation_and_body_frame(self):
        q = torch.tensor([[2**-.5, 0., 0., 2**-.5]])
        local = torch.tensor([[[1., 0., 0.], [0., 1., 0.]]])
        p = torch.tensor([[3., 4., 5.]])
        world = quat_apply(q[:, None], local) + p[:, None]
        torch.testing.assert_close(relative_bodies(p, q, world), local, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(orientation_error(q, -q), torch.zeros(1), atol=1e-3, rtol=0)

    def test_reward(self):
        s = state()
        errors = tracking_errors(s, s)
        actions = torch.zeros(3, 29)
        fail = torch.zeros(3, dtype=torch.bool)
        perfect, _ = tracking_reward(errors, actions, actions, fail)
        changed = state()
        changed['pos'][:, 0] += .5
        changed['bodies'][:, :, 0] += .5
        degraded, _ = tracking_reward(tracking_errors(changed, s), actions, actions, fail)
        self.assertTrue((degraded < perfect).all())
        self.assertTrue((tracking_errors(changed, s)['body_pos'] == 0).all())
        penalty, _ = tracking_reward(errors, actions, actions, ~fail)
        torch.testing.assert_close(perfect-penalty, torch.full((3,), 2.))

    def test_observation(self):
        s = state()
        previous = torch.zeros(3, 29)
        rem = torch.ones(3)
        obs = observations(s, s, s, previous, rem)
        self.assertEqual(obs.shape, (3, 214))
        self.assertTrue(torch.isfinite(obs).all())
        t = state()
        t['quat'] *= -1
        torch.testing.assert_close(obs, observations(s, t, t, previous, rem))


if __name__ == '__main__':
    unittest.main()

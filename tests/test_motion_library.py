import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from humanoid_il.motion.motion_library import MANIFEST_FORMAT, MotionLibrary
from humanoid_il.motion.reference import FORMAT
from humanoid_il.motion.tracking import TRACK_BODIES, observations


class MotionLibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.names = [f'joint_{i}' for i in range(29)]
        self.make_clip('a', 12, 0)
        self.make_clip('b', 9, 100, reverse=True)
        self.entries = [dict(name='a', path='a', start_frame=2, end_frame=10),
                        dict(name='b', path='b', start_frame=1, end_frame=6)]
        self.manifest = self.root / 'library.json'
        self.write_manifest()

    def make_clip(self, name, n, bias, reverse=False, fps=50):
        path = self.root / name
        path.mkdir(exist_ok=True)
        t = np.arange(n, dtype=np.float32)
        p = np.stack((t+bias, t*0, t*0+1), axis=-1)
        q = np.tile(np.array([1., 0., 0., 0.], np.float32), (n, 1))
        j = t[:, None]*.01 + np.arange(29, dtype=np.float32)[None, :]*.01 + bias*.01
        dq = j*.5
        bodies = p[:, None, :] + np.arange(len(TRACK_BODIES), dtype=np.float32)[None, :, None]*.1
        names, body_names = self.names, list(TRACK_BODIES)
        if reverse:
            names, body_names = names[::-1], body_names[::-1]
            j, dq, bodies = j[:, ::-1], dq[:, ::-1], bodies[:, ::-1]
        np.savez(path/'reference.npz', format=np.asarray(FORMAT), fps=np.asarray(fps, dtype=float), joint_names=np.asarray(names),
                 root_pos_w=p, root_quat_wxyz=q, joint_pos=j, joint_vel=dq, root_lin_vel_w=p*.1, root_ang_vel_w=p*.2)
        np.savez(path/'skeletons.npz', robot_names=np.asarray(body_names), robot_pos_w=bodies, robot_fps=np.asarray(fps, dtype=float))
        (path/'metadata.json').write_text(json.dumps({'gmr_model_sha256': 'a'*64}))

    def write_manifest(self):
        self.manifest.write_text(json.dumps(dict(format=MANIFEST_FORMAT, motions=self.entries)))

    def library(self, device='cpu', **kwargs):
        return MotionLibrary(self.manifest, device, episode_steps=4, **kwargs)

    def test_packing_crop_and_named_reordering(self):
        lib = self.library()
        self.assertEqual(lib.total_frames, 13)
        self.assertEqual(lib.offsets.tolist(), [0, 8])
        self.assertEqual(lib.valid_start_counts.tolist(), [4, 1])
        ids, frames = torch.tensor([1, 0, 1, 0]), torch.tensor([5, 2, 1, 9])
        out = lib.lookup(ids, frames)
        torch.testing.assert_close(out['pos'][:, 0], torch.tensor([105., 2., 101., 9.]))
        torch.testing.assert_close(out['joint_pos'][0], 1.05 + torch.arange(29)*.01)
        torch.testing.assert_close(out['joint_vel'][0], out['joint_pos'][0]*.5)
        torch.testing.assert_close(out['bodies'][0, :, 0], 105 + torch.arange(5)*.1)
        for k, value in out.items():
            torch.testing.assert_close(value, lib.lookup(ids, frames, check=False)[k])
        self.assertEqual(lib.summary()['packed_tensor_bytes'], 13*344+2*5*8)

    def test_explicit_sim_joint_order(self):
        lib = self.library(joint_names=self.names[::-1])
        out = lib.lookup(torch.tensor([0, 1]), torch.tensor([2, 1]))
        torch.testing.assert_close(out['joint_pos'][0], .02 + torch.arange(28, -1, -1)*.01)
        with self.assertRaises(ValueError):
            self.library(joint_names=['invalid']*29)

    def test_no_cross_clip_or_negative_indices(self):
        lib = self.library()
        for motion, frame in [(0, 10), (0, 1), (1, 0), (1, 6), (-1, 2), (2, 2)]:
            with self.assertRaises(IndexError):
                lib.lookup(torch.tensor([motion]), torch.tensor([frame]))
        with self.assertRaises(ValueError):
            lib.lookup(torch.tensor([0]), torch.tensor([2, 3]))
        with self.assertRaises(ValueError):
            lib.lookup(torch.tensor([0.]), torch.tensor([2]))
        self.assertEqual(lib.lookup(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))['joint_pos'].shape, (0, 29))

    def check_sampling(self, device):
        lib = self.library(device)
        g = torch.Generator(device=lib.device).manual_seed(13)
        ids, frames = lib.sample_windows(10000, g)
        self.assertTrue(((frames >= lib.starts[ids]) & (frames+4 < lib.ends[ids])).all())
        self.assertTrue((frames[ids == 1] == 1).all())
        self.assertTrue((torch.bincount(ids).float()/len(ids) - .5).abs().max() < .03)
        self.assertEqual(set(frames[ids == 0].cpu().tolist()), {2, 3, 4, 5})
        g.manual_seed(13)
        again = lib.sample_windows(10000, g)
        torch.testing.assert_close(ids, again[0]); torch.testing.assert_close(frames, again[1])
        current, target = lib.lookup(ids, frames), lib.lookup(ids, frames+1)
        obs = observations(current, current, target, torch.zeros(len(ids), 29, device=device), torch.ones(len(ids), device=device))
        self.assertEqual(obs.shape, (10000, 214))
        self.assertTrue(torch.isfinite(obs).all())
        self.assertTrue(all(v.device == lib.device for v in current.values()))
        lib.lookup(ids, frames+4)
        self.assertEqual(lib.sample_windows(0)[0].numel(), 0)
        self.assertEqual(lib.sample_starts(torch.tensor([1], device=device)).item(), 1)

    def test_cpu_sampling_and_tracking_contract(self):
        self.check_sampling('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_sampling_and_tracking_contract(self):
        self.check_sampling('cuda')

    def test_invalid_crop_duplicate_and_fps(self):
        self.entries[0]['end_frame'] = 6
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'crop'):
            self.library()
        self.entries[0]['end_frame'] = 10
        self.entries[1]['name'] = 'a'
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'unique'):
            self.library()
        self.entries[1]['name'] = 'b'
        self.write_manifest()
        self.make_clip('b', 9, 100, fps=30)
        with self.assertRaisesRegex(ValueError, '50 Hz'):
            self.library()

    def test_mismatched_fk_and_model(self):
        p = self.root/'b'/'skeletons.npz'
        with np.load(p) as data:
            values = dict(data)
        values['robot_fps'] = np.asarray(49.)
        np.savez(p, **values)
        with self.assertRaisesRegex(ValueError, 'FK skeleton'):
            self.library()
        self.make_clip('b', 9, 100, reverse=True)
        (self.root/'b'/'metadata.json').write_text(json.dumps({'gmr_model_sha256': 'b'*64}))
        with self.assertRaisesRegex(ValueError, 'different GMR'):
            self.library()

    def test_joint_limits(self):
        lib = self.library()
        lib.validate_joint_limits(torch.tensor([[-2., 2.]]*29))
        with self.assertRaisesRegex(ValueError, 'b: hard joint limit violation at frame 1'):
            lib.validate_joint_limits(torch.tensor([[-.8, .8]]*29))


if __name__ == '__main__':
    unittest.main()

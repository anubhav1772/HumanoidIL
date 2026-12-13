import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from humanoid_il.motion.tracking_record import transition_snapshot
from humanoid_il.motion.tracking_video import PeriodicVideoEnv


class FakeEnv:
    num_envs, num_actions, max_episode_length = 3, 29, 2
    start, end, step_dt, scale, device = 10, 20, .02, .25, 'cpu'
    names = [f'joint_{i}' for i in range(29)]
    tracked_body_names = ['body']
    reference_sha256, skeleton_sha256 = 'ref', 'skel'

    def __init__(self):
        self.index = torch.tensor([10, 11, 12])
        self.episode_length_buf = torch.zeros(3, dtype=torch.long)
        self.origins = torch.zeros(3, 3)
        self.record_env = None
        self.reset_ids = []

    def reset(self, ids=None, start_frames=None):
        self.reset_ids.append(ids.tolist())
        self.index[ids] = start_frames
        self.episode_length_buf[ids] = 0

    def get_observations(self):
        obs = torch.ones(3, 214)
        return obs, {'observations': {'critic': obs}}

    def state(self):
        return dict(pos=self.origins.clone(), quat=torch.tensor([[1.,0.,0.,0.]]*3), vel=torch.zeros(3,6),
                    joint_pos=torch.zeros(3,29), joint_vel=torch.zeros(3,29), bodies=torch.zeros(3,1,3))

    def reference(self, index):
        return self.state()

    def step(self, actions):
        self.last_actions = actions.clone()
        self.index += 1
        self.episode_length_buf += 1
        done = self.episode_length_buf >= 2
        metrics = {'reward':torch.tensor([1.,3.,999.]), 'failed':torch.zeros(3), 'completed':done.float()}
        if self.record_env is not None:
            self.recorded_transition = transition_snapshot(self, self.record_env, self.state(), self.state(), actions, actions,
                                                            actions, torch.zeros(3,3,2,3), metrics)
        obs, extras = self.get_observations()
        extras.update(metrics=metrics, time_outs=torch.zeros(3,dtype=torch.bool))
        return obs, metrics['reward'], done, extras


class PeriodicVideoTests(unittest.TestCase):
    def make_env(self, tmp):
        args = SimpleNamespace(num_envs=2, seed=42, output=Path(tmp), video_start_frame=None,
                               video_interval=100, video_model=Path('g1.xml'), video_gl='egl', video_fps=25)
        runner = Mock()
        runner.empirical_normalization = False
        runner.alg.policy.actor = torch.nn.Sequential(torch.nn.Linear(214,29),torch.nn.Tanh())
        return PeriodicVideoEnv(FakeEnv(), args), runner

    def test_schedule_isolation_and_terminal_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, runner = self.make_env(tmp)
            env.schedule(runner, 98)
            self.assertIsNone(env.actor)
            env.schedule(runner, 99)
            self.assertEqual(env.base.reset_ids, [[2]])
            self.assertEqual(env.base.index[:2].tolist(), [10,11])
            self.assertIsNot(env.actor, runner.alg.policy.actor)
            action = torch.zeros(2,29)
            for _ in range(2):
                obs, reward, done, extra = env.step(action)
                self.assertEqual(tuple(obs.shape), (2,214))
                self.assertEqual(tuple(done.shape), (2,))
                self.assertEqual(reward.tolist(), [1.,3.])
                self.assertEqual(extra['log']['Tracking/reward'].item(), 2.)
                self.assertEqual(tuple(env.base.last_actions.shape), (3,29))
            self.assertIsNone(env.actor)
            out = Path(tmp)/'videos/iter_000100'
            with np.load(out/'tracking_rollout.npz') as d:
                self.assertEqual(len(d['frame']), 3)
                self.assertTrue(d['completed'][-1])
            with patch.object(env, 'render_pending'):
                env.schedule(runner, 99)
            self.assertEqual(len(env.scheduled), 1)

    def test_render_failure_nonfatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, _ = self.make_env(tmp)
            env.pending.append((Path(tmp), 100, {'start_frame':12,'steps':2,'completed':True}))
            with patch('humanoid_il.motion.tracking_video.subprocess.run', side_effect=OSError('no GL')):
                env.render_pending(100)
            status = json.loads((Path(tmp)/'video_status.json').read_text())
            self.assertEqual(status['render_status'], 'failed')
            self.assertEqual(env.render_failures, 1)

    def test_fixed_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, runner = self.make_env(tmp)
            env.args.video_start_frame = 15
            env.schedule(runner, 99)
            self.assertEqual(env.base.index[-1].item(), 15)

if __name__ == '__main__':
    unittest.main()

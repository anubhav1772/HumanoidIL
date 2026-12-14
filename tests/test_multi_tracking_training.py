import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from humanoid_il.motion.multi_tracking_training import (MotionStats, StatsEnv, MultiPeriodicVideoEnv, evaluate_balanced,
                                                        stratified_assignments, validate_warm_start, warm_start_runner, video_assignment)
from humanoid_il.motion.tracking import ppo_config
from humanoid_il.scripts.motion.select_motion_crops import choose_crop
from test_tracking_periodic_video import FakeEnv


def library():
    return SimpleNamespace(device=torch.device('cpu'), num_motions=2, episode_steps=2,
                           clips=[dict(id=0, name='a', start_frame=10, end_frame=20, reference_sha256='a', skeleton_sha256='sa'),
                                  dict(id=1, name='b', start_frame=50, end_frame=60, reference_sha256='b', skeleton_sha256='sb')])


class FakeMultiEnv(FakeEnv):
    def __init__(self):
        super().__init__()
        self.library = library()
        self.motion_ids = torch.tensor([0, 1, 0])
        self.all_ids = torch.arange(3)
        self.index = torch.tensor([10, 51, 12])

    def reset(self, ids=None, start_frames=None, motion_ids=None):
        super().reset(ids, start_frames)
        self.motion_ids[ids] = motion_ids

    def step(self, actions):
        motion_ids = self.motion_ids.clone()
        obs, reward, done, extras = super().step(actions)
        extras.update(motion_ids=motion_ids, start_frames=self.index-self.episode_length_buf, frame_ids=self.index.clone())
        # Simulate auto-reset after snapshot, switching to the other reference.
        self.motion_ids[done] = 1-self.motion_ids[done]
        self.index[done] = torch.where(self.motion_ids[done] == 0, 10, 50)
        self.episode_length_buf[done] = 0
        return obs, reward, done, extras


class MultiTrainingTests(unittest.TestCase):
    def test_crop_boundaries_and_support(self):
        bad = np.zeros(12, dtype=bool)
        bad[5] = True
        support, distance = np.ones(11, dtype=bool), np.full(11, .01)
        result = choose_crop(bad, support, distance, 0, 12, 4, 50, .5, .1)
        self.assertEqual((result['start_frame'], result['end_frame']), (6,12))
        support[6:] = False
        result = choose_crop(bad, support, distance, 0, 12, 4, 50, .5, .1)
        self.assertEqual((result['start_frame'], result['end_frame']), (0,5))
        self.assertIsNone(choose_crop(bad, support, np.zeros(11), 0, 12, 4, 50, .5, .1))
        self.assertIsNone(choose_crop(bad, support, distance, 0, 12, 7, 50, .5, .1))

    def test_crop_exclusive_end_and_exact_horizon(self):
        result = choose_crop(np.zeros(6, bool), np.ones(5, bool), np.ones(5), 2, 5, 3, 50, 1., .1)
        self.assertEqual((result['start_frame'], result['end_frame']), (2,5))

    def test_stratified_and_round_robin(self):
        lib = library()
        ids, starts = stratified_assignments(lib, 3)
        self.assertEqual(ids.tolist(), [0,0,0,1,1,1])
        self.assertEqual(starts[[0,2,3,5]].tolist(), [10,17,50,57])
        self.assertEqual(stratified_assignments(lib, 1)[1].tolist(), [13,53])
        self.assertEqual([video_assignment(lib.clips, t, 100, 2, 42)[0]['id'] for t in [100,200,300,400]], [0,1,0,1])
        self.assertEqual(video_assignment(lib.clips, 100,100,2,42)[1], video_assignment(lib.clips,300,100,2,42)[1])

    def test_transition_weighted_metrics_and_no_episode_denominator(self):
        stats = MotionStats(library())
        with torch.inference_mode():
            stats.add(dict(motion_ids=torch.tensor([0,0,1]), metrics=dict(reward=torch.tensor([1.,3.,7.]),
                           completed=torch.tensor([0.,1.,0.]), failed=torch.tensor([0.,0.,0.]))))
            stats.add(dict(motion_ids=torch.tensor([1]), metrics=dict(reward=torch.tensor([9.]), completed=torch.tensor([0.]), failed=torch.tensor([0.]))))
        r = stats.report()
        self.assertEqual(r['Motion/a/reward'], 2.)
        self.assertEqual(r['Motion/b/reward'], 8.)
        self.assertEqual(r['Motion/a/completion_rate'], 1.)
        self.assertNotIn('Motion/b/completion_rate', r)
        self.assertEqual(stats.report()['Motion/a/transitions'], 0)

    def test_warm_start_contract_and_counter(self):
        cfg = ppo_config()
        keys = dict(episode_steps=200, action_scale=.25, physics_dt=.005, decimation=4, joint_names=['a'], body_names=['b'],
                    observation_dim=214, action_dim=29, reward_specs={})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model_1999.pt'
            (path.parent/'contract.json').write_text(json.dumps(dict(schema='humanoidil_g1_tracking_v1', **keys)))
            (path.parent/'config.json').write_text(json.dumps(dict(ppo=cfg)))
            validate_warm_start(path, dict(schema='humanoidil_g1_multi_tracking_v1', clips=[], **keys), cfg)
            with self.assertRaises(ValueError):
                validate_warm_start(path, dict(keys, action_scale=.5), cfg)
            runner = Mock()
            runner.current_learning_iteration = 1999
            result = warm_start_runner(runner, path)
            runner.load.assert_called_once_with(str(path), load_optimizer=False)
            self.assertEqual(runner.current_learning_iteration, 0)
            self.assertEqual(result['source_iteration'], 1999)

    def test_video_excluded_and_terminal_motion_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(num_envs=2, seed=42, output=Path(tmp), video_interval=100, video_model=Path('g1.xml'),
                                   video_gl='egl', video_fps=25, video_random_start=False)
            env = MultiPeriodicVideoEnv(FakeMultiEnv(), args)
            wrapper = StatsEnv(env)
            runner = Mock(empirical_normalization=False)
            runner.alg.policy.actor = torch.nn.Sequential(torch.nn.Linear(214,29), torch.nn.Tanh())
            env.schedule(runner, 199)
            self.assertEqual(env.base.motion_ids.tolist(), [0,1,1])
            self.assertEqual(env.base.index[-1].item(), 53)
            self.assertIsNot(env.actor, runner.alg.policy.actor)
            for _ in range(2):
                obs, reward, done, extra = wrapper.step(torch.zeros(2,29))
                self.assertEqual(obs.shape, (2,214))
                self.assertEqual(reward.tolist(), [1.,3.])
                self.assertEqual(extra['motion_ids'].tolist(), [0,1])
            stats = wrapper.evaluate()
            self.assertEqual(stats['Motion/b/transitions'], 2)
            self.assertEqual(stats['Motion/b/reward'], 3.)  # eval reward 999 excluded
            self.assertIsNone(env.actor)
            self.assertEqual(env.base.motion_ids[-1].item(), 0)
            out = Path(tmp)/'videos/iter_000200'
            meta = json.loads((out/'recording.json').read_text())
            self.assertEqual(meta['motion_name'], 'b')
            self.assertEqual(meta['reference_sha256'], 'b')
            with np.load(out/'tracking_rollout.npz') as d:
                self.assertEqual(d['frame'].tolist(), [53,54,55])
                self.assertTrue(d['completed'][-1])
            with patch('humanoid_il.motion.multi_tracking_training.subprocess.run', side_effect=OSError('no GL')):
                env.render_pending(201)
            self.assertEqual(json.loads((out/'video_status.json').read_text())['render_status'], 'failed')

    def test_balanced_eval_ignores_later_episodes(self):
        class EvalEnv:
            library = library()
            num_envs, num_actions, device, max_episode_length = 4, 29, 'cpu', 2
            all_ids = torch.arange(4)
            def reset(self, ids, start_frames, motion_ids):
                self.ids = motion_ids.clone()
                self.t = 0
            def get_observations(self):
                return torch.zeros(4,214), {}
            def step(self, actions):
                self.t += 1
                if self.t == 1:
                    done = torch.tensor([True,False,False,False])
                    failure, completion = done.float(), torch.zeros(4)
                    ids = self.ids.clone()
                else:
                    done = torch.ones(4,dtype=torch.bool)
                    failure, completion = torch.zeros(4), done.float()
                    ids = self.ids.clone(); ids[0] = 1  # already reset robot must not contaminate motion b
                metrics = dict(failed=failure, completed=completion, reward=torch.tensor([999. if self.t == 2 else 1.,2.,3.,4.]))
                return self.get_observations()[0], metrics['reward'], done, dict(motion_ids=ids, metrics=metrics)
        with tempfile.TemporaryDirectory() as tmp:
            r = evaluate_balanced(EvalEnv(), None, Path(tmp), 2)
            self.assertEqual(r['completed'], 3)
            self.assertEqual(r['failed'], 1)
            self.assertEqual(r['per_motion'][0]['completion_rate'], .5)
            self.assertAlmostEqual(r['per_motion'][0]['mean_step_metrics']['reward'], 5/3)
            self.assertEqual(r['per_motion'][1]['mean_step_metrics']['reward'], 3.5)


if __name__ == '__main__':
    unittest.main()

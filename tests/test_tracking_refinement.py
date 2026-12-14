import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from humanoid_il.motion.refinement import AdaptiveMotionSampler, RefinementStatsEnv, configure_exploration


class Library:
    num_motions, episode_steps, device = 8, 200, torch.device('cpu')
    clips = [dict(name=f'm{i}') for i in range(8)]
    starts = torch.arange(8) * 1000
    valid_start_counts = torch.arange(8) + 21

    def _sample_starts(self, ids, generator):
        return self.starts[ids] + (torch.rand(ids.shape, generator=generator) * self.valid_start_counts[ids]).long()


class Policy(torch.nn.Module):
    noise_std_type = 'log'

    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(2, 3)
        self.critic = torch.nn.Linear(2, 1)
        self.log_std = torch.nn.Parameter(torch.full((3,), math.log(3.92)))
        self.action_mean = torch.tensor([[.995, 0., -1.], [0., .5, -.98]])


class RefinementTests(unittest.TestCase):
    def test_sampler_uniform_prior_missing_episodes_and_bounds(self):
        lib = Library()
        sampler = AdaptiveMotionSampler(lib, alpha=1., beta=.5)
        torch.testing.assert_close(sampler.probabilities, torch.full((8,), .125))
        with torch.inference_mode():
            sampler.observe(torch.tensor([0, 0, 1, 2]), torch.tensor([10, 30, 200, 1]), torch.tensor([True, True, True, False]))
        sampler.update()
        self.assertEqual(sampler.duration.tolist(), [20., 200., 200., 200., 200., 200., 200., 200.])
        self.assertEqual(sampler.total_episodes.tolist(), [2., 1., 0., 0., 0., 0., 0., 0.])
        self.assertAlmostEqual(sampler.probabilities.sum().item(), 1., places=6)
        self.assertGreater(sampler.probabilities[0].item(), .125)
        self.assertGreaterEqual(sampler.probabilities.min().item(), .0625)
        ids, starts = sampler.sample(40000)
        self.assertTrue(((starts >= lib.starts[ids]) & (starts < lib.starts[ids] + lib.valid_start_counts[ids])).all())
        torch.testing.assert_close(torch.bincount(ids, minlength=8).float()/len(ids), sampler.probabilities, atol=.01, rtol=0)
        old = sampler.duration.clone()
        sampler.update()
        torch.testing.assert_close(old, sampler.duration)

    def test_sampler_ema_and_beta_zero(self):
        sampler = AdaptiveMotionSampler(Library(), alpha=.05, beta=0.)
        sampler.observe(torch.tensor([3]), torch.tensor([40]), torch.tensor([True]))
        sampler.update()
        self.assertAlmostEqual(sampler.duration[3].item(), 192.)
        torch.testing.assert_close(sampler.probabilities, torch.full((8,), .125))
        with self.assertRaises(ValueError):
            AdaptiveMotionSampler(Library(), min_duration=201)

    def test_noise_reset_projection_preserves_network_and_fresh_optimizer(self):
        policy = Policy()
        optimizer = torch.optim.Adam(policy.parameters(), lr=10.)
        runner = SimpleNamespace(alg=SimpleNamespace(policy=policy, optimizer=optimizer))
        weights = {k: v.clone() for k, v in policy.state_dict().items() if k != 'log_std'}
        handle, provenance = configure_exploration(runner, .5, .05, 1.)
        self.assertAlmostEqual(provenance['previous_std'][0], 3.92, places=5)
        torch.testing.assert_close(policy.log_std.exp(), torch.full((3,), .5))
        for k, v in weights.items():
            torch.testing.assert_close(v, policy.state_dict()[k])
        for sign in (-1., 1.):
            optimizer.zero_grad()
            (sign*policy.log_std.sum()).backward()
            optimizer.step()
            self.assertTrue((policy.log_std >= math.log(.05)-1e-6).all())
            self.assertTrue((policy.log_std <= 1e-6).all())
        with self.assertRaises(RuntimeError):
            configure_exploration(runner, .5, .05, 1.)
        handle.remove()

    def test_refinement_env_reset_routes_and_captures_before_parent_reset(self):
        # Stub only the simulator base, then execute the actual subclass methods.
        class Base:
            def __init__(self, args):
                self.device, self.num_envs = 'cpu', args.num_envs
                self.all_ids = torch.arange(args.num_envs)
                self.origins = torch.zeros(args.num_envs, 3)
                self.data = SimpleNamespace(root_link_pos_w=torch.tensor([[0.,0.,.3],[0.,0.,.8],[0.,0.,.2]]))
                self.library = SimpleNamespace(sample_windows=lambda n: (torch.full((n,), 7), torch.full((n,), 7000)))
                self.reset_calls = []
                self.reset()
            def reset(self, ids=None, starts=None, motions=None):
                self.reset_calls.append((ids, starts, motions))
                self.data.root_link_pos_w[:, 2] = .8
            def step(self, actions):
                self.data.root_link_pos_w[:, 2] = torch.tensor([.3,.8,.2])
                self.reset(torch.tensor([0,2]))
                return None, None, torch.tensor([True,False,True]), dict(metrics=dict(
                    failed=torch.tensor([1.,0.,1.]), root_pos_error=torch.tensor([.1,.1,.7]), root_rot_error=torch.tensor([.1,.1,1.3])))
        module_names = ('humanoid_il.envs.g1.g1_multi_tracking_env', 'humanoid_il.envs.g1.g1_tracking_env')
        stub_multi, stub_single = (ModuleType(name) for name in module_names)
        stub_multi.G1MultiTrackingEnv = Base
        stub_single.tensor_view = lambda x: x
        path = Path(__file__).resolve().parents[1]/'humanoid_il/envs/g1/g1_refinement_tracking_env.py'
        spec = importlib.util.spec_from_file_location('test_refinement_env', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dict(zip(module_names, (stub_multi, stub_single)))):
            spec.loader.exec_module(module)
        env = module.G1RefinementTrackingEnv(SimpleNamespace(num_envs=3))
        env.training_envs = 2
        seen = []
        def sample(n):
            seen.append(n)
            return torch.full((n,), 3), torch.full((n,), 3000)
        env.sampler = SimpleNamespace(sample=sample)
        env.reset(torch.tensor([2]), torch.tensor([123]), torch.tensor([1]))
        self.assertEqual(seen, [])
        _, _, _, extras = env.step(torch.zeros(3,29))
        self.assertEqual(seen, [1])
        ids, starts, motions = env.reset_calls[-1]
        self.assertEqual(ids.tolist(), [0,2])
        self.assertEqual(motions.tolist(), [3,7])
        self.assertEqual(starts.tolist(), [3000,7000])
        self.assertEqual(extras['metrics']['termination_root_height'].tolist(), [1.,0.,1.])
        self.assertEqual(extras['metrics']['termination_root_position'].tolist(), [0.,0.,1.])
        self.assertEqual(extras['metrics']['termination_root_orientation'].tolist(), [0.,0.,1.])

    def test_rollout_diagnostics_pre_reset_and_training_only(self):
        lib = Library()
        class Env:
            library, device = lib, lib.device
            def step(self, actions):
                return None, torch.ones(2), torch.tensor([True, False]), dict(
                    motion_ids=torch.tensor([3, 1]), start_frames=torch.tensor([3010, 1005]), frame_ids=torch.tensor([3070, 1010]),
                    metrics=dict(failed=torch.tensor([1.,0.]), completed=torch.zeros(2), reward=torch.ones(2),
                                 termination_root_height=torch.tensor([1.,0.]), termination_root_position=torch.tensor([1.,0.]),
                                 termination_root_orientation=torch.zeros(2)))
        sampler = AdaptiveMotionSampler(lib, alpha=1.)
        wrapper = RefinementStatsEnv(Env(), sampler)
        wrapper.policy = Policy()
        with torch.inference_mode():
            wrapper.step(torch.tensor([[2., -1., 0.], [-2., 0., .1]]))
        report = wrapper.evaluate()
        self.assertAlmostEqual(report['Policy/action_clip_fraction'], 2/6)
        self.assertAlmostEqual(report['Policy/deterministic_saturation_fraction'], 2/6)
        self.assertEqual(report['Termination/root_height'], 1)
        self.assertEqual(report['Termination/root_position_fraction_of_failures'], 1.)
        self.assertEqual(report['Sampling/m3/episode_length_ema'], 60.)
        self.assertEqual(report['Sampling/m1/episode_length_ema'], 200.)
        self.assertEqual(report['Sampling/m3/transition_fraction'], .5)
        self.assertEqual(report['Motion/m3/failed'], 1)
        self.assertEqual(wrapper.evaluate()['Termination/failures'], 0)


if __name__ == '__main__':
    unittest.main()

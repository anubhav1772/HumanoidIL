import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from humanoid_il.motion.refinement import AdaptiveMotionSampler, configure_exploration, install_exploration_projection
from humanoid_il.motion.refinement_checkpoint import (STATE_KEY, sampler_state, restore_sampler, restore_refinement_state,
    install_refinement_checkpoint_writer, validate_refinement_resume)
from humanoid_il.motion.smoothness import smoothness_metrics, SmoothnessStats
from humanoid_il.motion.multi_tracking_training import evaluate_balanced, MultiPeriodicVideoEnv
from humanoid_il.scripts.motion.train_tracking import resume_runner
from test_tracking_refinement import Library, Policy
from test_multi_tracking_training import library, FakeMultiEnv

CFG = dict(adaptive_sampling=True, refine_exploration=True, diagnostics=True, sampling_alpha=.05, sampling_beta=.5,
           sampling_exponent=1., sampling_min_duration=25, refine_std=.5, std_min=.05, std_max=1., refine_entropy=.0005, refine_lr=.0001)


class FakeRunner:
    def __init__(self):
        policy = Policy()
        self.alg = SimpleNamespace(policy=policy, optimizer=torch.optim.Adam(policy.parameters(), lr=.0001), learning_rate=.0001)
        self.current_learning_iteration = 499
    def save(self, path, infos=None):
        torch.save(dict(model_state_dict=self.alg.policy.state_dict(), optimizer_state_dict=self.alg.optimizer.state_dict(),
                        iter=self.current_learning_iteration, infos=infos), path)
    def load(self, path, load_optimizer=True):
        d = torch.load(path, weights_only=False)
        self.alg.policy.load_state_dict(d['model_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(d['optimizer_state_dict'])
        self.current_learning_iteration = d['iter']
        return d['infos']


class ContinuationTests(unittest.TestCase):
    def test_checkpoint_roundtrip_rng_adam_noise_and_iteration(self):
        lib = Library()
        sampler = AdaptiveMotionSampler(lib, seed=42)
        sampler.observe(torch.tensor([0,3]), torch.tensor([40,15]), torch.tensor([True,True]))
        sampler.update()
        sampler.sample(30)
        runner = FakeRunner()
        handle, _ = configure_exploration(runner, .5, .05, 1.)
        loss = runner.alg.policy.log_std.sum() + runner.alg.policy.actor.weight.sum()
        loss.backward(); runner.alg.optimizer.step()
        handle.remove()
        runner.alg.optimizer.param_groups[0]['lr'] = .00023
        runner.alg.learning_rate = .00023
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model_499.pt'
            install_refinement_checkpoint_writer(runner, sampler, CFG)
            runner.save(path, infos={'note':'preserved'})
            payload = torch.load(path, weights_only=False)
            self.assertEqual(payload['infos']['note'], 'preserved')
            self.assertEqual(payload['infos'][STATE_KEY]['iteration'], 499)
            self.assertFalse(path.with_name(path.name+'.tmp').exists())
            target = FakeRunner()
            target_sampler = AdaptiveMotionSampler(lib, seed=99)
            resume_runner(target, path)
            report = restore_refinement_state(target, path, target_sampler, CFG)
            self.assertTrue(report['sampler_rng_restored'])
            self.assertEqual(target.current_learning_iteration, 500)
            self.assertEqual(target.alg.learning_rate, .00023)
            for k,v in runner.alg.policy.state_dict().items():
                torch.testing.assert_close(v, target.alg.policy.state_dict()[k])
            for k in runner.alg.optimizer.state_dict()['state']:
                for field, value in runner.alg.optimizer.state_dict()['state'][k].items():
                    torch.testing.assert_close(value, target.alg.optimizer.state_dict()['state'][k][field])
            for a,b in zip(sampler.sample(100), target_sampler.sample(100)):
                torch.testing.assert_close(a,b)
            before = target.alg.policy.log_std.clone()
            projection = install_exploration_projection(target,.05,1.)
            torch.testing.assert_close(before,target.alg.policy.log_std)
            target.alg.optimizer.zero_grad()
            target.alg.optimizer.param_groups[0]['lr'] = 100.
            (-target.alg.policy.log_std.sum()).backward(); target.alg.optimizer.step()
            self.assertTrue((target.alg.policy.log_std <= 0).all())
            projection.remove()

    def test_legacy_final_report_only_and_explicit_opt_in(self):
        sampler = AdaptiveMotionSampler(Library())
        sampler.observe(torch.tensor([3]), torch.tensor([50]), torch.tensor([True])); sampler.update()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); ckpt = root/'model_499.pt'
            runner = FakeRunner(); runner.save(ckpt)
            (root/'run.json').write_text(json.dumps(dict(status='complete',last_iteration=499,refinement=CFG)))
            (root/'sampling_final.json').write_text(json.dumps(sampler.report()))
            other = FakeRunner(); resume_runner(other,ckpt)
            target = AdaptiveMotionSampler(Library(),seed=77)
            with self.assertRaisesRegex(ValueError,'explicit'):
                restore_refinement_state(other,ckpt,target,CFG)
            result = restore_refinement_state(other,ckpt,target,CFG,allow_legacy=True)
            self.assertEqual(result['sampler_resume'],'legacy_final_report')
            self.assertFalse(result['sampler_rng_restored'])
            torch.testing.assert_close(target.duration,sampler.duration)
            torch.testing.assert_close(target.probabilities,sampler.probabilities)
            torch.testing.assert_close(target.total_episodes,sampler.total_episodes)
            (root/'run.json').write_text(json.dumps(dict(status='complete',last_iteration=498,refinement=CFG)))
            with self.assertRaisesRegex(ValueError,'final model'):
                restore_refinement_state(other,ckpt,target,CFG,allow_legacy=True)

    def test_contract_validation_and_sampler_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model_499.pt'
            (path.parent/'config.json').write_text(json.dumps(dict(refinement=CFG,environment=dict(num_envs=2048,seed=42))))
            validate_refinement_resume(path,dict(CFG,smoothness_diagnostics=True),2048,42)
            for cfg,n,s in [(dict(CFG,sampling_beta=.7),2048,42),(CFG,64,42),(CFG,2048,43),(dict(CFG,adaptive_sampling=False),2048,42)]:
                with self.assertRaises(ValueError): validate_refinement_resume(path,cfg,n,s)
        sampler = AdaptiveMotionSampler(Library())
        state = sampler_state(sampler)
        for key,value in [('names',['bad']),('probabilities',torch.ones(8)),('duration',torch.full((8,),float('nan'))),('length_sum',torch.ones(8))]:
            corrupted = dict(state, **{key:value})
            with self.assertRaises(ValueError): restore_sampler(sampler,corrupted)


class SmoothnessTests(unittest.TestCase):
    def test_units_reference_subtraction_and_validity(self):
        age = torch.tensor([0,1,2]); zero = torch.zeros(3,2); one = torch.ones(3,2)
        values, valid = smoothness_metrics(.02,age,one,zero,zero,one*.04,zero,one*.04,zero,one*.02,zero,one*.02,zero)
        torch.testing.assert_close(values['residual_action_rate_rms'],torch.full((3,),50.))
        torch.testing.assert_close(values['residual_action_acceleration_rms'],torch.full((3,),2500.))
        torch.testing.assert_close(values['joint_acceleration_rms'],torch.full((3,),2.))
        torch.testing.assert_close(values['reference_acceleration_rms'],torch.ones(3))
        torch.testing.assert_close(values['joint_acceleration_error_rms'],torch.ones(3))
        torch.testing.assert_close(values['command_velocity_error_rms'],torch.ones(3))
        self.assertEqual(valid['residual_action_rate_rms'].tolist(),[False,True,True])
        self.assertEqual(valid['residual_action_acceleration_rms'].tolist(),[False,False,True])

    def test_masks_and_eval_robot_slicing(self):
        stats = SmoothnessStats(library())
        extra = dict(motion_ids=torch.tensor([0,0,1]),smoothness=dict(rate=torch.tensor([999.,2.,7.])),smoothness_valid=dict(rate=torch.tensor([False,True,True])))
        stats.add(extra,active=torch.tensor([True,True,False]))
        report = stats.report()
        self.assertEqual(report['overall']['mean']['rate'],2.)
        self.assertEqual(report['per_motion'][1]['valid_samples']['rate'],0)
        self.assertNotIn('rate',report['per_motion'][1]['mean'])
        env = MultiPeriodicVideoEnv(FakeMultiEnv(),SimpleNamespace(num_envs=2))
        obs,ex = env._slice(torch.zeros(3,214),dict(extra,observations={'critic':torch.zeros(3,214)}))
        self.assertEqual(ex['smoothness']['rate'].tolist(),[999.,2.])
        self.assertEqual(ex['smoothness_valid']['rate'].tolist(),[False,True])

    def test_balanced_eval_excludes_reset_episodes_and_invalid_derivatives(self):
        class Env:
            library = library(); num_envs=4; num_actions=29; device='cpu'; max_episode_length=2
            all_ids=torch.arange(4)
            def reset(self,ids,start_frames,motion_ids): self.ids=motion_ids.clone(); self.t=0
            def get_observations(self): return torch.zeros(4,214),{}
            def step(self,action):
                self.t+=1
                done=torch.tensor([True,False,False,False]) if self.t==1 else torch.ones(4,dtype=torch.bool)
                ids=self.ids.clone()
                if self.t==2: ids[0]=1
                failed=done.float() if self.t==1 else torch.zeros(4)
                completed=torch.zeros(4) if self.t==1 else done.float()
                return self.get_observations()[0],torch.ones(4),done,dict(motion_ids=ids,metrics=dict(failed=failed,completed=completed),
                    smoothness=dict(rate=torch.tensor([999.,2.,3.,4.])),smoothness_valid=dict(rate=torch.full((4,),self.t==2)))
        with tempfile.TemporaryDirectory() as tmp:
            result=evaluate_balanced(Env(),None,Path(tmp),2)
            self.assertEqual(result['completed'],3)
            smooth=result['smoothness']
            self.assertEqual(smooth['overall']['valid_samples']['rate'],3)
            self.assertEqual(smooth['overall']['mean']['rate'],3.)
            self.assertEqual(smooth['per_motion'][0]['mean']['rate'],2.)

    def test_pre_reset_physical_snapshot_and_partial_history_reset(self):
        # Stub Isaac's base methods, execute the real refinement subclass.
        class Base:
            def __init__(self,args):
                self.device='cpu'; self.num_envs=2; self.step_dt=.02; self.scale=.25
                self.all_ids=torch.arange(2); self.previous=torch.zeros(2,2); self.episode_length_buf=torch.zeros(2,dtype=torch.long)
                self.index=torch.zeros(2,dtype=torch.long); self.origins=torch.zeros(2,3)
                self.limits=torch.tensor([[[-10.,10.],[-10.,10.]]]).expand(2,-1,-1)
                self.qvel=torch.zeros(2,2); self.bodies=torch.zeros(2,5,3)
                self.data=SimpleNamespace(root_link_pos_w=torch.tensor([[0.,0.,.8],[0.,0.,.8]]))
                self.reset()
            def reset(self,ids=None,starts=None,motions=None):
                ids=self.all_ids if ids is None else ids
                self.previous[ids]=0; self.episode_length_buf[ids]=0; self.index[ids]=0; self.qvel[ids]=0; self.bodies[ids]=0
                self.data.root_link_pos_w[ids,2]=.8
            def reference(self,index): return dict(joint_pos=torch.zeros(2,2),joint_vel=torch.zeros(2,2))
            def state(self): return dict(joint_vel=self.qvel,bodies=self.bodies)
            def step(self,actions):
                self.qvel.add_(.04); self.bodies[:,:,0].add_(.02); self.episode_length_buf+=1; self.index+=1
                done=torch.tensor([self.index[0]>=3,False])
                self.data.root_link_pos_w[done,2]=.3
                self._pre_reset_diagnostics(actions,actions*.25,self.state(),self.reference(self.index),torch.ones(2,2,dtype=torch.bool))
                self.previous.copy_(actions); self.reset(done.nonzero().flatten())
                return None,None,done,dict(metrics=dict(failed=done.float(),root_pos_error=torch.zeros(2),root_rot_error=torch.zeros(2)))
        names=('humanoid_il.envs.g1.g1_multi_tracking_env','humanoid_il.envs.g1.g1_tracking_env')
        multi,single=(ModuleType(n) for n in names); multi.G1MultiTrackingEnv=Base;single.tensor_view=lambda x:x
        spec=importlib.util.spec_from_file_location('smooth_env',Path(__file__).resolve().parents[1]/'humanoid_il/envs/g1/g1_refinement_tracking_env.py')
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,dict(zip(names,(multi,single)))): spec.loader.exec_module(module)
        env=module.G1RefinementTrackingEnv(SimpleNamespace(num_envs=2,smoothness_diagnostics=True))
        for a in [.1,.2,.3]: _,_,done,ex=env.step(torch.full((2,2),a))
        self.assertTrue(done[0]); self.assertTrue(ex['smoothness_valid']['residual_action_acceleration_rms'][0])
        torch.testing.assert_close(ex['smoothness']['joint_acceleration_rms'],torch.full((2,),2.))
        self.assertEqual(env._smooth_previous_previous[0].tolist(),[0.,0.])
        _,_,_,ex=env.step(torch.full((2,2),.4))
        self.assertEqual(ex['smoothness_valid']['residual_action_rate_rms'].tolist(),[False,True])
        self.assertEqual(ex['smoothness_valid']['left_loaded_ankle_xy_speed'].tolist(),[False,True])


if __name__=='__main__': unittest.main()

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from humanoid_il.motion.motion_library import MotionLibrary
from humanoid_il.motion.multi_tracking_training import evaluate_balanced, validate_warm_start, stratified_assignments
from humanoid_il.motion.tracking import ppo_config
from humanoid_il.motion.reference import sha256
from humanoid_il.scripts.motion.batch_retarget import MANIFEST, SCHEMA as PLAN_SCHEMA, read, write
from humanoid_il.scripts.motion.prepare_generalization import (make_plan, curate, identities, disjoint, validate_suite, long_manifest)
import test_multiskill


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        factory = test_multiskill.MultiSkillTests()
        self.train = factory.make_bundle(self.root, 'walk1_subject1', 'train', n=650)
        self.short = factory.make_bundle(self.root, 'run1_subject1', 'train', n=240)
        self.held = [factory.make_bundle(self.root, name, 'heldout', n=n) for name,n in
                     [('walk1_subject2', 600), ('run1_subject2', 550), ('aiming1_subject2', 300), ('dance1_subject2', 320)]]
        self.train_manifest = self.root/'train.json'
        write(self.train_manifest, dict(format=MANIFEST, motions=[dict(name=r['name'],path=r['bundle'],start_frame=0,
              end_frame=n) for r,n in [(self.train,650),(self.short,240)]]))
        self.plan = self.root/'plan.json'
        write(self.plan, dict(schema=PLAN_SCHEMA, model_sha256='a'*64, deployment_info_sha256='b'*64,
                              gmr_revision='rev', max_source_frames=0, rows=self.held))
        write(self.root/'provenance.json', dict(plan_sha256=sha256(self.plan), train=identities(self.train_manifest),
              train_manifest_sha256=sha256(self.train_manifest), excluded_training_sources=[r['source_sha256'] for r in [self.train,self.short]]))
        self.out = self.root/'suite'
        self.args = SimpleNamespace(plan=self.plan, train_manifest=self.train_manifest, output=self.out, long_steps=500, allow_partial=False)
        self.ckpt = self.root/'checkpoints'/'model.pt'
        self.ckpt.parent.mkdir()
        self.cfg = ppo_config()
        self.contract = dict(schema='humanoidil_g1_multi_tracking_v1', clips=identities(self.train_manifest), episode_steps=200,
             action_scale=.25, physics_dt=.005, decimation=4, joint_names=['a'], body_names=['b'], observation_dim=214, action_dim=29, reward_specs={})
        write(self.ckpt.parent/'contract.json', self.contract)
        write(self.ckpt.parent/'config.json', dict(ppo=self.cfg))

    def test_prepare_and_validate_suite(self):
        curate(self.args)
        report = read(self.out/'suite.json')
        self.assertEqual(report['missing_skills'], [])
        self.assertEqual(set(report['suites']), {'heldout','long_train','long_heldout'})
        self.assertEqual(len(report['suites']['heldout']['clips']),4)
        self.assertEqual([c['name'] for c in report['suites']['long_train']['clips']],['walk1_subject1'])
        self.assertEqual(report['suites']['long_train']['excluded'],['run1_subject1'])
        for key, spec in report['suites'].items():
            path = self.out/spec['manifest']
            info = validate_suite(self.out/'suite.json', path, self.ckpt, spec['episode_steps'])
            self.assertEqual(info['suite'], key)
            lib = MotionLibrary(path, episode_steps=spec['episode_steps'])
            ids, starts = stratified_assignments(lib, 32)
            self.assertTrue(((starts+spec['episode_steps']) < lib.ends[ids]).all())
        with self.assertRaisesRegex(ValueError,'horizon'):
            validate_suite(self.out/'suite.json', self.out/'library_long_train.json', self.ckpt, 200)
        path = self.out/'library_heldout.json'
        spec = read(path);spec['motions'][0]['start_frame'] += 1;write(path,spec,replace=True)
        with self.assertRaisesRegex(ValueError,'changed'):
            validate_suite(self.out/'suite.json',path,self.ckpt,200)

    def test_no_source_leakage(self):
        train = identities(self.train_manifest)
        with self.assertRaisesRegex(ValueError,'overlap'):
            disjoint(train, [dict(train[0],name='walk9_subject9')])
        with self.assertRaisesRegex(ValueError,'provenance'):
            disjoint(train,[dict(train[0],name='walk9_subject9',source_sha256='new',reference_sha256='new',gmr_config_sha256='other')])

    def test_long_horizon_contract_guard(self):
        extended = dict(self.contract,episode_steps=500)
        with self.assertRaisesRegex(ValueError,'episode_steps'):
            validate_warm_start(self.ckpt,extended,self.cfg)
        validate_warm_start(self.ckpt,extended,self.cfg,allow_horizon_change=True)
        with self.assertRaisesRegex(ValueError,'action_scale'):
            validate_warm_start(self.ckpt,dict(extended,action_scale=.5),self.cfg,allow_horizon_change=True)
        with self.assertRaisesRegex(ValueError,'strictly longer'):
            validate_warm_start(self.ckpt,self.contract,self.cfg,allow_horizon_change=True)

    def test_shortage_not_silently_relaxed(self):
        old = read(self.plan);old['rows'] = self.held[1:];write(self.plan,old,replace=True)
        provenance = read(self.root/'provenance.json');provenance['plan_sha256']=sha256(self.plan);write(self.root/'provenance.json',provenance,replace=True)
        curate(self.args)
        self.assertFalse((self.out/'library_heldout.json').exists())
        self.assertEqual(read(self.out/'suite.json')['missing_skills'],['walk'])
        self.args.output = self.root/'partial';self.args.allow_partial=True
        curate(self.args)
        self.assertEqual(len(read(self.args.output/'library_heldout.json')['motions']),3)

    def test_plan_supplements_only_disjoint_candidates(self):
        raw = self.root/'raw';raw.mkdir()
        for i in range(1,5):
            (raw/f'walk9_subject{i}.bvh').write_text(f'source {i}')
        original = self.root/'original.json'
        old = read(self.plan);old['rows'] += [self.train,self.short];write(original,old)
        args = SimpleNamespace(original_plan=original,train_manifest=self.train_manifest,raw_root=raw,output=self.root/'new',
                               supplement_skills=['walk'],extra_per_skill=2,seed=42)
        make_plan(args)
        rows = read(args.output/'plan.json')['rows']
        self.assertEqual(len(rows),6)
        self.assertTrue(all(r['split']=='heldout' for r in rows))
        self.assertTrue(all(r['skill']=='walk' for r in rows[-2:]))

    def test_continuous_500_steps_and_first_episode_only(self):
        path = self.root/'long.json';long_manifest(self.train_manifest,path,500)
        lib = MotionLibrary(path,episode_steps=500)
        class Env:
            library=lib
            num_envs,num_actions,device,max_episode_length=2,29,'cpu',500
            all_ids=torch.arange(2)
            def reset(self,ids,start_frames,motion_ids):
                self.t=0;self.ids=motion_ids;self.resets=1
            def get_observations(self):
                return torch.zeros(2,214),{}
            def step(self,actions):
                self.t+=1
                fail=torch.tensor([self.t==201,False]);complete=torch.tensor([False,self.t==500])
                return self.get_observations()[0],torch.ones(2),fail|complete,dict(motion_ids=self.ids,metrics=dict(failed=fail.float(),completed=complete.float(),reward=torch.ones(2)))
        env=Env();r=evaluate_balanced(env,None,self.root,2)
        self.assertEqual(env.t,500);self.assertEqual(env.resets,1)
        self.assertEqual(r['completed'],1);self.assertEqual(r['failed'],1)
        self.assertEqual(r['mean_steps'],350.5)
        self.assertEqual(r['per_motion'][0]['unique_start_frames'],2)

if __name__=='__main__':
    unittest.main()

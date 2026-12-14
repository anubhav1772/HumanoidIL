import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from humanoid_il.motion.reference import FORMAT, sha256
from humanoid_il.motion.tracking import TRACK_BODIES
from humanoid_il.motion.motion_library import MotionLibrary
from humanoid_il.scripts.motion.batch_retarget import (SCHEMA, SKILLS, curate, make_plan, preview, process, read, skill_of,
                                                        split_candidates, write)
from humanoid_il.scripts.motion.train_multiskill import launch, summarize, validated_manifest


class MultiSkillTests(unittest.TestCase):
    def test_source_disjoint_and_deterministic(self):
        rows = [dict(name=f'{s}1_subject{i}', source_sha256=f'{s}{i}', skill=s, seed=False) for s in SKILLS for i in range(1,6)]
        seeds = [dict(rows[0], seed=True, split='train'), dict(rows[1], seed=True, split='train')]
        a = split_candidates(rows, seeds, 42, 4, 2, 2)
        b = split_candidates(rows[::-1], seeds, 42, 4, 2, 2)
        self.assertEqual(a, b)
        self.assertEqual(len({r['source_sha256'] for r in a}), len(a))
        self.assertEqual(sum(r['split'] == 'train' and r['skill'] == 'walk' for r in a), 2)
        self.assertEqual(sum(r['split'] == 'heldout' and r['skill'] == 'walk' for r in a), 2)
        with self.assertRaises(ValueError):
            skill_of('fallAndGetUp1_subject1')

    def make_bundle(self, root, name, split, n=12, support=True, velocity=0, seed=False):
        skill = skill_of(name)
        bundle = root/'bundles'/name
        audit = root/'audits'/name
        bundle.mkdir(parents=True)
        audit.mkdir(parents=True)
        t = np.arange(n, dtype=np.float32)/50
        pos = np.stack((t*.5, t*0, t*0+.8), axis=1)
        q = np.tile([1.,0.,0.,0.], (n,1)).astype('f')
        j = np.repeat(t[:,None]*.1, 29, axis=1)
        np.savez(bundle/'reference.npz', format=np.asarray(FORMAT), fps=np.asarray(50.), root_pos_w=pos,
                 root_quat_wxyz=q, root_lin_vel_w=np.tile([.5,0.,0.], (n,1)), root_ang_vel_w=np.zeros((n,3)),
                 joint_pos=j, joint_vel=np.full((n,29),.1), joint_names=np.asarray([f'j{i}' for i in range(29)]))
        np.savez(bundle/'skeletons.npz', robot_names=np.asarray(TRACK_BODIES), robot_pos_w=np.repeat(pos[:,None,:],5,axis=1), robot_fps=np.asarray(50.))
        meta = dict(source_sha256=name, gmr_model_sha256='a'*64, deployment_info_sha256='b'*64,
                    gmr_revision='rev', gmr_config_sha256='c'*64, processed_frames=n, source_frames=n)
        write(bundle/'metadata.json', meta)
        write(audit/'quality.json', dict(schema='humanoidil_motion_quality_v1', reference_sha256=sha256(bundle/'reference.npz'),
              model_sha256='a'*64, mujoco_version='3.13.0', frames=n, fps=50., joints=dict(velocity_violation_segments=velocity),
              thresholds=dict(contact_height_m=.02, vertical_speed_m_s=.2, penetration_m=.005, slip_speed_m_s=.05,
                              collision_depth_m=.002, joint_limit_rad=1e-5)))
        np.savez(audit/'quality.npz', clearance=np.zeros((n,2,4)), stance_interval=np.full((n-1,2,4),support),
                 slip_speed=np.zeros((n-1,2,4)), self_collision_depth=np.zeros(n), nonfoot_floor_depth=np.zeros(n),
                 joint_limit_violation=np.zeros(n,dtype=bool))
        row = dict(name=name, skill=skill, split=split, seed=seed, source_sha256=name, bundle=str(bundle), audit=str(audit))
        if seed:
            row.update(start_frame=1, end_frame=n, seed_reference_sha256=sha256(bundle/'reference.npz'), seed_skeleton_sha256=sha256(bundle/'skeletons.npz'))
        return row

    def fixture(self, root, blocked=False):
        rows = [self.make_bundle(root, 'walk1_subject1', 'train', seed=True), self.make_bundle(root, 'walk1_subject2', 'heldout'),
                self.make_bundle(root, 'aiming1_subject1', 'train', support=not blocked), self.make_bundle(root, 'aiming1_subject2', 'heldout'),
                self.make_bundle(root, 'aiming1_subject3', 'train', velocity=1)]
        plan = root/'plan.json'
        write(plan, dict(schema=SCHEMA, gmr_model_sha256='a'*64, model_sha256='a'*64, deployment_info_sha256='b'*64,
                         gmr_revision='rev', max_source_frames=0, rows=rows))
        args = SimpleNamespace(plan=plan, output=root/'curated', skills=['walk','aiming'], clips_per_skill=1, heldout_per_skill=1,
                               episode_steps=4, min_frames=6, min_joint_activity=.05)
        curate(args)
        return args.output/'review.json'

    def test_curate_and_library_and_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self.fixture(Path(tmp))
            train, review, rows = validated_manifest(report, 'train')
            heldout, _, _ = validated_manifest(report, 'heldout')
            self.assertEqual(review['selected']['train'], ['walk1_subject1','aiming1_subject1'])
            self.assertEqual(rows['aiming1_subject3']['status'], 'excluded_velocity_violations')
            self.assertEqual(read(train)['motions'][0]['start_frame'], 1)
            self.assertEqual(MotionLibrary(train, episode_steps=4).num_motions, 2)
            self.assertEqual(MotionLibrary(heldout, episode_steps=4).num_motions, 2)
            args = SimpleNamespace(review=report, split='train', mode='train', approve=False)
            with self.assertRaisesRegex(ValueError, 'approve'):
                launch(args, [])
            args.approve = True
            with self.assertRaisesRegex(ValueError, 'override'):
                launch(args, ['--manif', 'x'])
            args.split = 'heldout'
            with self.assertRaisesRegex(ValueError, 'train split'):
                launch(args, [])
            args.mode = 'eval'
            with patch('humanoid_il.scripts.motion.train_multi_tracking.main') as trainer, patch('sys.argv', ['test']):
                launch(args, ['--checkpoint','fake.pt'])
                import sys
                self.assertIn('--transfer-eval', sys.argv)
                self.assertIn(str(heldout), sys.argv)
                trainer.assert_called_once()
            # Integrity check catches changed arrays, not just modified manifest text.
            (Path(rows['walk1_subject1']['bundle'])/'reference.npz').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'changed'):
                validated_manifest(report, 'train')

    def test_block_on_training_shortage(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self.fixture(Path(tmp), blocked=True)
            data = read(report)
            self.assertEqual(data['status'], 'blocked_training_quota')
            self.assertFalse((report.parent/'library_train.json').exists())
            self.assertTrue((report.parent/'library_heldout.json').exists())
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                validated_manifest(report, 'train')

    def test_plan_and_resume_existing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/'raw'; raw.mkdir()
            for skill in SKILLS:
                for i in range(1,5):
                    (raw/f'{skill}1_subject{i}.bvh').write_text(f'{skill}-{i}')
            gmr = root/'GMR'
            model = gmr/'assets/unitree_g1/g1_mocap_29dof.xml'
            model.parent.mkdir(parents=True)
            model.write_text('fake model')
            deploy = root/'deployment.json'; deploy.write_text('{}')
            batch = root/'batch'
            args = SimpleNamespace(raw_root=raw, batch_root=batch, gmr=gmr, deployment_info=deploy, seed_manifest=None,
                                   max_source_frames=600, seed=42, train_candidates=4, heldout_candidates=2, clips_per_skill=2)
            with patch('subprocess.check_output', return_value='rev\n'):
                make_plan(args)
            plan = read(batch/'plan.json')
            self.assertEqual(len(plan['rows']),16)
            self.assertEqual(sum(r['split'] == 'heldout' for r in plan['rows']),4)
            for row in plan['rows']:
                r = self.make_bundle(batch, row['name'], row['split'])
                bundle = Path(r['bundle']); audit = Path(r['audit'])
                meta = read(bundle/'metadata.json')
                meta.update(source_sha256=row['source_sha256'], gmr_model_sha256=sha256(model), deployment_info_sha256=sha256(deploy))
                write(bundle/'metadata.json', meta, replace=True)
                q = read(audit/'quality.json'); q['model_sha256'] = sha256(model)
                write(audit/'quality.json', q, replace=True)
            with patch('subprocess.check_output', return_value='rev\n'), patch('subprocess.run') as subprocess_run:
                process(SimpleNamespace(plan=batch/'plan.json', plot=False))
                subprocess_run.assert_not_called()
            self.assertEqual(read(batch/'process_report.json')['status'], 'complete')

    def test_preview_slices_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.fixture(root)
            model = root/'model.xml'; model.write_text('fake model')
            from humanoid_il.motion.reference import load_reference
            calls = []
            def fake_run(cmd, **kwargs):
                ref = load_reference(Path(cmd[cmd.index('--motion')+1]))
                calls.append(ref['root_pos_w'].copy())
            with patch('humanoid_il.scripts.motion.batch_retarget.sha256', return_value='a'*64), patch('subprocess.run', side_effect=fake_run):
                preview(SimpleNamespace(review=report, split='train', name='walk1_subject1', model=model,
                                        output=root/'previews', video_fps=25, gl='egl'))
            self.assertEqual(len(calls),1)
            self.assertEqual(len(calls[0]),11)
            self.assertAlmostEqual(float(calls[0][0,0]), .01)

    def test_skill_metrics_transition_weighted(self):
        def row(name, complete, steps, reward):
            return dict(name=name, episodes=2, completed=complete, failed=2-complete, incomplete=0, mean_steps=steps,
                        mean_step_metrics=dict(reward=reward))
        run = dict(status='complete', stage='balanced physical evaluation', mode='ppo', per_motion=[
            row('walk1',2,200,5), row('walk2',0,50,1), row('run1',1,100,3)])
        result = summarize(run, {'walk1':'walk','walk2':'walk','run1':'run'})
        self.assertEqual(result['per_skill'][0]['completion_rate'], .5)
        self.assertAlmostEqual(result['per_skill'][0]['mean_step_metrics']['reward'], 4.2)
        self.assertEqual(result['macro_skill_completion_rate'], .5)


if __name__ == '__main__':
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from humanoid_il.dataset.diagnostics import ActionAudit, compare_splits
from humanoid_il.dataset.statistics import analyze_split
from humanoid_il.dataset.report import write_report


class DiagnosticTests(unittest.TestCase):
    def test_exact_audit_bound_and_attribution(self):
        audit = ActionAudit(2, 100, top_k=1)
        actions = np.array([[100, 0], [-101, 0], [0, 1000]])
        audit.update(actions, np.array([1, 2, 2]), np.arange(3), np.zeros(3), np.zeros(3), np.array([False, False, True]), 'shard_000001.npz', 9)
        result = audit.result()
        self.assertEqual(result['flagged_rows'], 2)
        self.assertEqual(result['affected_episodes'], {'2': 2})
        self.assertEqual(result['channel_exceedances'], [1, 1])
        self.assertEqual(result['top_rows'][0]['row'], 11)
        self.assertAlmostEqual(result['flagged_energy_fraction'], (101**2+1000**2)/(100**2+101**2+1000**2))

    def test_rare_outlier_missed_by_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); results={}; samples={}
            for split in ('train','validation'):
                folder=root/split; folder.mkdir(); n,t=2,20; count=n*t
                rng=np.random.default_rng(5); joints=[f'joint_{i}' for i in range(29)]
                obs=rng.normal(size=(count,1060)).astype(np.float32); act=rng.normal(size=(count,29)).astype(np.float32)
                # Select a row known not to be in the report's 2-row sample.
                chosen=np.random.default_rng(42).choice(count,2,replace=False); row=next(i for i in range(count) if i not in chosen)
                if split=='train': act[row,12]=25000
                done=np.zeros(count,bool); done[-n:]=True
                data=dict(observation=obs,expert_action=act,executed_action=act,reward=np.ones(count,np.float32),done=done,timeout=done,teacher_control=np.ones(count,bool),episode_id=np.tile(np.arange(n),t),episode_step=np.repeat(np.arange(t),n),env_id=np.tile(np.arange(n),t))
                for i,(lo,hi) in enumerate(((0,20),(20,40))): np.savez(folder/f'shard_{i:06d}.npz',**{k:v[lo:hi] for k,v in data.items()})
                meta=dict(task='g1_loco',obs_dim=1060,history_length=10,action_dim=29,num_envs=n,transitions=count,completed_steps=t,shards=2,done_count=2,timeout_count=2,status='complete',policy_dt=.02,observation_joint_names=joints,action_joint_names=joints,seed=5,run_id=split,checkpoint_sha256='synthetic',action_scale=.25,clean=False)
                (folder/'metadata.json').write_text(json.dumps(meta))
                results[split],samples[split]=analyze_split(folder,2,2)
            r=results['train']; self.assertEqual(r['action_audit']['flagged_rows'],1); self.assertEqual(r['diagnostics']['review_episode_ids'],[row%2]); self.assertLess(np.abs(samples['train'][:,106:135]).max(),100)
            self.assertEqual(len(compare_splits(results,samples)),135)
            output=root/'report'; write_report(output,results,samples)
            self.assertIn('HOLD', (output/'report.html').read_text())
            self.assertFalse((output/'normalization.npz').exists()); self.assertTrue((output/'normalization_raw_review.npz').exists())
            manifest=json.loads((output/'review_manifest.json').read_text()); self.assertEqual(manifest['splits']['train']['approved_exclusions'],[])
            self.assertEqual(manifest['splits']['train']['candidate_episode_ids'],[row%2])


if __name__=='__main__':
    unittest.main()

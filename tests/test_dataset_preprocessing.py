import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from humanoid_il.dataset.preprocessing import prepare
from humanoid_il.dataset.expert_dataset import ExpertDataset


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root/'raw'
        self.manifest = self.root/'review.json'
        self.output = self.root/'processed'
        self.expected = {}
        entries = {}
        for split in ('train','validation','test'):
            folder = self.raw/split
            folder.mkdir(parents=True)
            n,t,d,a = 2,6,4,2
            count = n*t
            rng = np.random.default_rng(42)
            obs = rng.normal(size=(count,d)).astype(np.float32)
            act = rng.normal(size=(count,a)).astype(np.float32)
            if split == 'train':
                act[2,0] = 25000
                obs[4,0] = 500
            ids = np.tile(np.arange(n),t) + np.repeat([0,0,0,2,2,2],n)
            steps = np.repeat([0,1,2,0,1,2],n)
            done = np.repeat([False,False,True,False,False,True],n)
            timeout = done.copy()
            if split == 'train':
                timeout[4] = False
            data = dict(observation=obs,expert_action=act,executed_action=act,teacher_control=np.ones(count,bool),episode_id=ids.astype(np.int64),episode_step=steps.astype(np.int64),env_id=np.tile(np.arange(n),t).astype(np.int64),done=done,timeout=timeout,reward=np.ones(count,np.float32))
            for i,(lo,hi) in enumerate(((0,4),(4,8),(8,12))):
                np.savez(folder/f'shard_{i:06d}.npz',**{k:v[lo:hi] for k,v in data.items()})
            meta = dict(task='synthetic',obs_dim=d,action_dim=a,history_length=1,policy_dt=.02,checkpoint_sha256='same',observation_joint_names=['j1','j2'],action_joint_names=['j1','j2'],action_scale=.25,run_id=split,status='complete',num_envs=n,completed_steps=t,transitions=count,shards=3,done_count=4,timeout_count=int(timeout.sum()))
            (folder/'metadata.json').write_text(json.dumps(meta))
            entries[split] = dict(run_id=split,checkpoint_sha256='same',action_limit=100,candidate_episode_ids=[0] if split=='train' else [],affected_episode_counts={'0':1} if split=='train' else {},non_timeout_episode_ids=[0] if split=='train' else [],approved_exclusions=[])
            keep = ids!=0 if split=='train' else np.ones(count,bool)
            self.expected[split] = (obs[keep],act[keep],np.flatnonzero(keep),obs,act)
        self.manifest.write_text(json.dumps(dict(status='review_only',splits=entries)))

    def test_cross_shard_filter_normalization_and_loader(self):
        before = {p:p.read_bytes() for p in self.raw.rglob('*') if p.is_file()}
        prepare(self.raw,self.output,self.manifest,[0],'Confirmed divergence',batch_rows=3)
        for split,(obs,act,rows,raw_obs,raw_act) in self.expected.items():
            folder = self.output/split
            np.testing.assert_array_equal(np.load(folder/'observations.npy'),obs)
            np.testing.assert_array_equal(np.load(folder/'expert_actions.npy'),act)
            np.testing.assert_array_equal(np.load(folder/'source_row.npy'),rows)
            result = json.loads((folder/'statistics.json').read_text())
            np.testing.assert_allclose(result['raw']['observation']['variance'],raw_obs.astype(float).var(0),rtol=1e-10)
            np.testing.assert_allclose(result['retained']['action']['variance'],act.astype(float).var(0),rtol=1e-10)
            ds = ExpertDataset(folder)
            np.testing.assert_array_equal(ds[0][0].numpy(),obs[0]); self.assertEqual(len(ds),len(obs))
        with np.load(self.output/'normalization.npz') as norm:
            obs = self.expected['train'][0]
            self.assertEqual(int(norm['count']),9)
            np.testing.assert_allclose(norm['mean'],obs.astype(float).mean(0),rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(norm['variance'],obs.astype(float).var(0),rtol=1e-6)
        a = ExpertDataset(self.output/'train',max_samples=3,seed=7)
        b = ExpertDataset(self.output/'train',max_samples=5,seed=7)
        np.testing.assert_array_equal(a.indices,b.indices[:3])
        self.assertTrue((self.output/'report.html').exists())
        self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_unapproved_outlier_rejected(self):
        with self.assertRaisesRegex(ValueError,'retained raw action exceedances'):
            prepare(self.raw,self.output,self.manifest)
        self.assertFalse(self.output.exists())

    def test_unknown_approval_rejected(self):
        with self.assertRaisesRegex(ValueError,'unreviewed exclusion'):
            prepare(self.raw,self.output,self.manifest,[99],'Unknown episode')
        self.assertFalse(self.output.exists())

    def test_wrong_run_rejected(self):
        m=json.loads(self.manifest.read_text()); m['splits']['train']['run_id']='wrong'; self.manifest.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'run_id mismatch'):
            prepare(self.raw,self.output,self.manifest,[0],'Confirmed')

    def test_holdout_approval_rejected(self):
        m=json.loads(self.manifest.read_text()); m['splits']['test']['approved_exclusions']=[dict(episode_id=0,reason='bad')]; self.manifest.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'Validation/test exclusions'):
            prepare(self.raw,self.output,self.manifest,[0],'Confirmed')


if __name__=='__main__':
    unittest.main()

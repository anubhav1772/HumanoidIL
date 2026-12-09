import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from humanoid_il.dataset.statistics import RunningMoments, analyze_split
from humanoid_il.dataset.report import write_report


class DatasetStatisticsTest(unittest.TestCase):
    def test_moments(self):
        x = np.arange(30).reshape(10, 3)
        stats = RunningMoments(3)
        stats.update(x[:4])
        stats.update(x[4:])
        np.testing.assert_allclose(stats.result()['mean'], x.mean(0))
        np.testing.assert_allclose(stats.result()['variance'], x.var(0))

    def test_shards_and_report(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'train'
            path.mkdir()
            n, t, history = 2, 7, 10
            joints = [f'joint_{i}' for i in range(29)]
            rng = np.random.default_rng(42)
            obs = rng.normal(size=(t*n,106*history)).astype(np.float32)
            actions = np.repeat(np.array([0,1,2,10,11,12,13],dtype=np.float32),n)[:,None] * np.ones((1,29),dtype=np.float32)
            done = np.repeat([False,False,True,False,False,False,True],n)
            ids = np.concatenate([np.arange(n)+n*(i>=3) for i in range(t)])
            steps = np.repeat([0,1,2,0,1,2,3],n)
            data = dict(observation=obs,expert_action=actions,executed_action=actions,reward=np.ones(t*n,dtype=np.float32),done=done,timeout=done,teacher_control=np.ones(t*n,dtype=bool),episode_id=ids,episode_step=steps,env_id=np.tile(np.arange(n),t))
            for i,(a,b) in enumerate([(0,4),(4,8),(8,14)]):
                np.savez(path/f'shard_{i:06d}.npz',**{k:v[a:b] for k,v in data.items()})
            meta=dict(task='g1_loco',obs_dim=106*history,history_length=history,action_dim=29,num_envs=n,transitions=t*n,completed_steps=t,shards=3,done_count=4,timeout_count=4,status='complete',policy_dt=.02,observation_joint_names=joints,action_joint_names=joints,seed=42,run_id='synthetic',checkpoint_sha256='synthetic',action_scale=.25,clean=False)
            (path/'metadata.json').write_text(json.dumps(meta))
            r,sample=analyze_split(path,14,2)
            np.testing.assert_allclose(r['observation']['mean'],obs.mean(0),atol=1e-6)
            self.assertEqual(r['action_difference']['count'],10)
            np.testing.assert_allclose(r['action_difference']['mean'],1)
            self.assertEqual(r['action_second_difference']['count'],6)
            np.testing.assert_allclose(r['action_second_difference']['mean'],0)
            self.assertEqual([e['length'] for e in r['episodes']],[3,3,4,4])
            self.assertEqual(r['open_episodes'],0)
            output=Path(temp)/'report'
            write_report(output,{'train':r},{'train':sample})
            self.assertTrue((output/'report.html').exists())
            self.assertEqual(np.load(output/'normalization.npz')['mean'].shape,(1060,))


if __name__=='__main__':
    unittest.main()

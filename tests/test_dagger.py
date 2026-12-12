import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from humanoid_il.dataset.dagger_dataset import DaggerDataset, RoundWriter, file_hash, validate_lineage
from humanoid_il.models import MLPPolicy, ObservationNormalizer
from humanoid_il.scripts.bc.common import atomic_checkpoint, dataset_contract, restore_model
from humanoid_il.scripts.bc.evaluate_bc import evaluate_checkpoint
from humanoid_il.scripts.dagger.collect_dagger import mix_actions
from humanoid_il.scripts.dagger.train_dagger import train


class TestDagger(unittest.TestCase):
    def test_mixture(self):
        student, expert = torch.zeros(128, 2), torch.ones(128, 2)
        for beta in [0., 0.4, 1.]:
            action, mask = mix_actions(student, expert, beta, torch.Generator().manual_seed(8))
            torch.testing.assert_close(action, torch.where(mask[:, None], expert, student))
            if beta in (0., 1.):
                self.assertEqual(mask.sum().item(), int(beta*128))
            else:
                self.assertTrue(0 < mask.sum() < 128)

    def make_round(self, path, contract, parent_hash, iteration=1, seed=3001, extreme=False, complete=True):
        meta = dict(dataset_contract=contract, student_checkpoint_sha256=parent_hash,
                    expert_checkpoint_sha256=contract['source_contract']['checkpoint_sha256'],
                    iteration=iteration, seed=seed, raw_action_limit=100.)
        w = RoundWriter(path, 2, 2, 4, 2, meta)
        for i in range(2 if complete else 1):
            obs = np.full((2, 4), i+1, np.float32)
            expert = np.full((2, 2), 101. if extreme else 2., np.float32)
            student = np.zeros((2, 2), np.float32)
            teacher = np.array([False, True])
            w.append(obs, expert, student, np.where(teacher[:, None], expert, student), np.ones(2),
                     np.array([i==0, i==1]), np.array([False, i==1]), teacher)
        w.finish(complete)

    def test_round_and_reset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'round'
            contract = dict(source_contract=dict(obs_dim=4, action_dim=2, checkpoint_sha256='teacher'))
            self.make_round(p, contract, 'parent')
            ds = DaggerDataset(p, contract)
            self.assertEqual(len(ds), 4)
            np.testing.assert_array_equal(np.load(p/'episode_id.npy'), [0, 1, 2, 1])
            np.testing.assert_array_equal(np.load(p/'episode_step.npy'), [0, 0, 0, 1])
            torch.testing.assert_close(ds[0][1], torch.full((2,), 2.))
            self.assertEqual(ds.meta['online_mse'], 4.)
            self.assertEqual(ds.meta['premature_count'], 1)
            self.assertEqual(ds.meta['teacher_fraction'], .5)
            ds.validate_labels(100.)
            with self.assertRaises(ValueError):
                DaggerDataset(p, {})

    def test_reject_incomplete_and_extreme(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            c = dict(source_contract=dict(obs_dim=4, action_dim=2, checkpoint_sha256='teacher'))
            self.make_round(p/'incomplete', c, 'parent', complete=False)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                DaggerDataset(p/'incomplete', c)
            self.make_round(p/'extreme', c, 'parent', extreme=True)
            with self.assertRaisesRegex(ValueError, 'excessive'):
                DaggerDataset(p/'extreme', c).validate_labels(100.)

    def make_original(self, root):
        rng = np.random.default_rng(8)
        for split, n in [('train', 32), ('validation', 12), ('test', 8)]:
            p = root/split
            p.mkdir(parents=True)
            x = rng.normal(size=(n, 4)).astype(np.float32)
            y = x[:, :2].copy()
            np.save(p/'observations.npy', x)
            np.save(p/'expert_actions.npy', y)
            source = dict(task='g1_loco', obs_dim=4, action_dim=2, policy_dt=.02, history_length=1,
                          checkpoint_sha256='teacher', observation_joint_names=['a','b'], action_joint_names=['a','b'], action_scale=.25, run_id=split)
            (p/'metadata.json').write_text(json.dumps(dict(format='humanoidil_bc_npy_v1', status='complete', split=split, transitions=n, source_metadata=source)))
            if split == 'train':
                np.savez(root/'normalization.npz', mean=x.mean(0), variance=x.var(0), count=np.int64(n))
        return dataset_contract(root)

    def test_train_two_rounds_and_control(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); root = p/'data'; c = self.make_original(root)
            model = MLPPolicy(ObservationNormalizer(torch.zeros(4), torch.ones(4)), 2, (8,))
            parent = p/'baseline.pt'
            atomic_checkpoint(parent, dict(format='humanoidil_bc_checkpoint_v1', architecture=dict(obs_dim=4, action_dim=2, hidden_dims=[8]),
                              model=model.state_dict(), dataset_contract=c, config=dict(max_samples=None, seed=42), mean_action=torch.zeros(2), epoch=1))
            original_hash = file_hash(parent)
            r1 = p/'r1'; self.make_round(r1, c, original_hash)
            def args(checkpoint, rounds, output, iteration, control=False):
                return argparse.Namespace(student_checkpoint=checkpoint, rounds=rounds, output=output, iteration=iteration, control=control,
                       dataset_root=root, updates=3, batch_size=8, val_interval=2, learning_rate=.001, weight_decay=1e-5,
                       max_grad_norm=1., label_max_abs=100., device='cpu', seed=42, num_workers=0, logger='none', wandb_mode='online')
            train(args(parent, [r1], p/'fit1', 1))
            first = p/'fit1/checkpoints/last.pt'
            m1, s1 = restore_model(first, 'cpu')
            self.assertEqual(s1['dagger']['aggregate_samples'], 36)
            self.assertEqual(s1['dagger']['sample_presentations'], 24)
            torch.testing.assert_close(m1.normalizer.mean, model.normalizer.mean)
            torch.testing.assert_close(m1.normalizer.inv_std, model.normalizer.inv_std)
            r2 = p/'r2'; self.make_round(r2, c, file_hash(first), 2, 3002)
            with self.assertRaisesRegex(ValueError, 'exactly once'):
                validate_lineage([DaggerDataset(r2, c)], s1, file_hash(first), 'dagger', 2)
            train(args(first, [r1,r2], p/'fit2', 2))
            _, s2 = restore_model(p/'fit2/checkpoints/last.pt', 'cpu')
            self.assertEqual(s2['dagger']['aggregate_samples'], 40)
            result = evaluate_checkpoint(p/'fit2/checkpoints/last.pt', root, 'validation', p/'eval', device='cpu')
            self.assertAlmostEqual(result['mse'], s2['validation']['mse'], places=6)
            train(args(parent, [], p/'control', 1, True))
            _, sc = restore_model(p/'control/checkpoints/last.pt', 'cpu')
            self.assertEqual(sc['dagger']['sample_presentations'], s1['dagger']['sample_presentations'])
            self.assertEqual(sc['dagger']['dagger_samples'], 0)
            self.assertEqual(file_hash(parent), original_hash)


if __name__ == '__main__':
    unittest.main()

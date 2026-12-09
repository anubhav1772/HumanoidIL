import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from humanoid_il.algorithms import BehaviorCloning, ImitationMetrics, evaluate
from humanoid_il.dataset.expert_dataset import ExpertDataset
from humanoid_il.models import MLPPolicy, ObservationNormalizer
from humanoid_il.scripts.bc.common import restore_model, training_statistics
from humanoid_il.scripts.bc.evaluate_bc import evaluate_checkpoint
from humanoid_il.scripts.bc.train_bc import train


class TestBehaviorCloning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_sample_weighted_metrics(self):
        target = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        prediction = torch.tensor([[0., 2.], [1., 1.], [5., 2.]])
        mean = torch.tensor([2., 3.])
        metrics = ImitationMetrics(2, torch.device('cpu'), mean)
        metrics.update(prediction[:2], target[:2])
        metrics.update(prediction[2:], target[2:])
        result = metrics.result()
        self.assertEqual(result['samples'], 3)
        error = prediction-target
        self.assertAlmostEqual(result['mse'], error.square().double().mean().item())
        self.assertAlmostEqual(result['mae'], error.abs().double().mean().item())
        np.testing.assert_allclose(result['joint_rmse'], error.square().mean(0).sqrt().numpy())
        self.assertAlmostEqual(result['mean_mse'], (target-mean).square().double().mean().item())
        self.assertAlmostEqual(result['zero_mse'], target.square().double().mean().item())
        self.assertAlmostEqual(result['skill_vs_mean'], 1-result['mse']/result['mean_mse'])
        self.assertEqual(result['max_abs_error'], 4.)

    def test_constant_baseline_zero_denominator(self):
        metrics = ImitationMetrics(2, torch.device('cpu'), torch.ones(2))
        metrics.update(torch.zeros(3, 2), torch.ones(3, 2))
        self.assertIsNone(metrics.result()['skill_vs_mean'])

    def test_learning_and_frozen_normalizer(self):
        model = MLPPolicy(ObservationNormalizer(torch.zeros(4), torch.ones(4)), action_dim=2, hidden_dims=(32, 16))
        x = torch.randn(64, 4)
        y = x[:, :2]*2+1
        bc = BehaviorCloning(model, learning_rate=0.01)
        before = torch.nn.functional.mse_loss(model(x), y).item()
        buffers = {k: v.clone() for k, v in model.normalizer.named_buffers()}
        for _ in range(150):
            bc.update(x, y)
        after = torch.nn.functional.mse_loss(model(x), y).item()
        self.assertLess(after, before*0.02)
        for k, v in model.normalizer.named_buffers():
            torch.testing.assert_close(v, buffers[k], rtol=0, atol=0)
        with self.assertRaises(FloatingPointError):
            bc.update(x, torch.full_like(y, float('nan')))

    def make_data(self, root):
        rng = np.random.default_rng(8)
        for split, n in [('train', 65), ('validation', 23), ('test', 17)]:
            path = root/split
            path.mkdir(parents=True)
            x = rng.normal(size=(n, 4)).astype(np.float32)
            y = (x[:, :2]*2+1).astype(np.float32)
            np.save(path/'observations.npy', x)
            np.save(path/'expert_actions.npy', y)
            source = dict(task='synthetic', obs_dim=4, action_dim=2, policy_dt=0.02, history_length=1,
                          checkpoint_sha256='synthetic', observation_joint_names=['j0','j1'], action_joint_names=['j0','j1'], action_scale=0.25, run_id=split)
            (path/'metadata.json').write_text(json.dumps(dict(format='humanoidil_bc_npy_v1', status='complete', split=split, transitions=n, source_metadata=source)))
            if split == 'train':
                np.savez(root/'normalization.npz', mean=x.mean(0), variance=x.var(0), count=np.int64(n))

    def test_subset_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'dataset'
            self.make_data(root)
            dataset = ExpertDataset(root/'train', max_samples=21, seed=42)
            mean_action, mean, var = training_statistics(dataset, fit_obs=True, chunk_size=7)
            x = np.load(root/'train'/'observations.npy')[dataset.indices]
            y = np.load(root/'train'/'expert_actions.npy')[dataset.indices]
            np.testing.assert_allclose(mean, x.mean(0, dtype=np.float64), atol=1e-10)
            np.testing.assert_allclose(var, x.var(0, dtype=np.float64), atol=1e-10)
            np.testing.assert_allclose(mean_action.numpy(), y.mean(0, dtype=np.float64), rtol=1e-7)

    def test_training_and_checkpoint_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base/'dataset'
            self.make_data(root)
            cfg = yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/bc/g1_mlp.yaml').read_text())
            cfg.update(dataset_root=str(root), device='cpu', hidden_dims=[32,16], epochs=8, batch_size=16,
                       max_samples=49, validation_max_samples=19, normalization_scope='subset_train', learning_rate=0.01, logging={'backend': 'none'})
            output = base/'run'
            with contextlib.redirect_stdout(io.StringIO()):
                train(cfg, output)
                result = evaluate_checkpoint(output/'checkpoints/best.pt', root, 'validation', base/'eval', device='cpu', batch_size=7)
                trained = evaluate_checkpoint(output/'checkpoints/last.pt', root, 'train', base/'train_eval', device='cpu')
            self.assertEqual(result['samples'], 23)
            self.assertEqual(trained['samples'], 49)
            history = [json.loads(line) for line in (output/'history.jsonl').read_text().splitlines()]
            initial = json.loads((output/'initial_validation.json').read_text())
            self.assertEqual(len(history), 8)
            summary = json.loads((output/'summary.json').read_text())
            self.assertAlmostEqual(summary['best_validation_mse'], min(h['validation']['mse'] for h in history))
            self.assertLess(summary['best_validation_mse'], initial['mse'])
            model, state = restore_model(output/'checkpoints/best.pt', torch.device('cpu'))
            self.assertEqual(state['epoch'], summary['best_epoch'])
            self.assertEqual(state['validation']['samples'], 19)
            ds = ExpertDataset(root/'train', max_samples=49)
            mean_action, mean, variance = training_statistics(ds, fit_obs=True)
            torch.testing.assert_close(model.normalizer.mean, torch.from_numpy(mean.astype(np.float32)))
            torch.testing.assert_close(state['mean_action'], mean_action)
            self.assertTrue((base/'eval/joint_metrics.csv').exists())
            # The metadata fingerprint, not the directory name, identifies the dataset.
            meta = root/'validation/metadata.json'
            meta.write_text(meta.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                evaluate_checkpoint(output/'checkpoints/best.pt', root, 'validation', base/'bad', device='cpu')


if __name__ == '__main__':
    unittest.main()

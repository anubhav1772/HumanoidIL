import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from humanoid_il.models import MLPPolicy, ObservationNormalizer


class TestStudentPolicy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_normalization_formula(self):
        mean = torch.tensor([2., -3., 0.])
        variance = torch.tensor([4., 9., 0.])
        x = torch.tensor([[4., 0., 0.], [0., -6., 0.]])
        norm = ObservationNormalizer(mean, variance)
        torch.testing.assert_close(norm(x), (x - mean) / torch.sqrt(variance + 1e-6))
        self.assertTrue(torch.isfinite(norm(x)).all())
        self.assertEqual(list(norm.parameters()), [])
        self.assertEqual(set(dict(norm.named_buffers())), {"mean", "inv_std"})
        torch.testing.assert_close(norm(x[0]), norm(x)[0])

    def test_invalid_statistics_and_shapes(self):
        for mean, var in [([0, 1], [1]), ([0], [-1]), ([float('nan')], [1]), ([0], [float('inf')]), ([], [])]:
            with self.assertRaises(ValueError):
                ObservationNormalizer(mean, var)
        with self.assertRaises(ValueError):
            ObservationNormalizer([0], [1], eps=0)
        norm = ObservationNormalizer([0, 0], [1, 1])
        with self.assertRaises(ValueError):
            norm(torch.zeros(3))

    def test_npz_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "normalization.npz"
            np.savez(path, mean=np.array([1, 2], np.float32), variance=np.array([1, 4], np.float32), count=np.int64(100))
            norm = ObservationNormalizer.from_npz(path, expected_dim=2, expected_count=100)
            torch.testing.assert_close(norm(torch.tensor([1., 2.])), torch.zeros(2))
            for checks in [{"expected_dim": 3}, {"expected_count": 99}]:
                with self.assertRaises(ValueError):
                    ObservationNormalizer.from_npz(path, **checks)
            np.savez(path, mean=np.zeros(2), variance=np.ones(2), count=np.int64(0))
            with self.assertRaises(ValueError):
                ObservationNormalizer.from_npz(path)
            with self.assertRaises(ValueError):
                ObservationNormalizer.from_npz(Path(tmp) / "normalization_raw_review.npz")

    def test_shape_and_parameter_count(self):
        model = MLPPolicy(ObservationNormalizer(torch.zeros(1060), torch.ones(1060)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 711197)
        self.assertEqual(model(torch.randn(8, 1060)).shape, (8, 29))
        self.assertEqual(model(torch.randn(1060)).shape, (29,))
        self.assertIsInstance(model.actor[-1], nn.Linear)

    def test_gradients_and_frozen_buffers(self):
        model = MLPPolicy(ObservationNormalizer(torch.zeros(5), torch.ones(5)), action_dim=3, hidden_dims=(16, 8))
        before = {k: v.clone() for k, v in model.normalizer.named_buffers()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = nn.functional.mse_loss(model(torch.randn(32, 5)), torch.randn(32, 3))
        optimizer.zero_grad()
        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        optimizer.step()
        for k, v in model.normalizer.named_buffers():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
            self.assertFalse(v.requires_grad)

    def test_serialization(self):
        model = MLPPolicy(ObservationNormalizer([2, 3], [4, 9]), action_dim=3, hidden_dims=(8,)).eval()
        x = torch.randn(4, 2)
        clone = MLPPolicy(ObservationNormalizer([0, 0], [1, 1]), action_dim=3, hidden_dims=(8,)).eval()
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(x), clone(x))
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "policy.pt")
            torch.jit.script(model).save(path)
            exported = torch.jit.load(path).eval()
            torch.testing.assert_close(model(x), exported(x))
            torch.testing.assert_close(model(x[0]), exported(x[0]))


if __name__ == "__main__":
    unittest.main()

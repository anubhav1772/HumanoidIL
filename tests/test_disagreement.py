import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Import the isolated helper without loading the simulator or package registry.
path = Path(__file__).resolve().parents[1] / 'humanoid_il/evaluation/disagreement.py'
spec = importlib.util.spec_from_file_location('disagreement', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ExpertDisagreement = module.ExpertDisagreement


class DisagreementTest(unittest.TestCase):
    def test_mse_and_failure_window(self):
        d = ExpertDisagreement(['a', 'b'], 0.5)
        for i in range(4):
            d.update([[i, 0], [0, 0]], [[0, 0], [0, 0]], [i in (1, 2), False], [i == 1, False])
        with tempfile.TemporaryDirectory() as output:
            r = d.save(output)
            self.assertAlmostEqual(r['online_mse'], 7 / 8)
            self.assertEqual(r['premature_count'], 1)
            self.assertEqual(r['timeout_count'], 1)
            self.assertEqual(r['pre_failure_samples'], 1)
            self.assertAlmostEqual(r['pre_failure_mse'], 2.0)
            with np.load(Path(output) / 'disagreement.npz') as data:
                self.assertEqual(data['mse'].shape, (4, 2))
            self.assertEqual(json.loads((Path(output) / 'disagreement.json').read_text()), r)

    def test_no_failure(self):
        d = ExpertDisagreement(['a'], 0.02)
        d.update([[1]], [[1]], [False], [False])
        with tempfile.TemporaryDirectory() as output:
            r = d.save(output)
            self.assertEqual(r['online_mse'], 0)
            self.assertIsNone(r['pre_failure_mse'])

    def test_invalid_actions(self):
        d = ExpertDisagreement(['a'], 0.02)
        with self.assertRaises(ValueError):
            d.update([[float('nan')]], [[1]], [False], [False])
        with self.assertRaises(ValueError):
            d.update([[1, 2]], [[1, 2]], [False], [False])


if __name__ == '__main__':
    unittest.main()

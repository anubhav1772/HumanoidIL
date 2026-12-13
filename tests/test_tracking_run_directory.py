import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from humanoid_il.scripts.motion.train_tracking import create_run_directory


class TrackingRunDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'tracking_ppo'
        self.now = datetime(2026, 12, 13, 14, 0, tzinfo=timezone.utc)

    def create(self, **kwargs):
        return create_run_directory(self.root, 'train', 2048, 42, now=self.now, **kwargs)

    def test_existing_parent_and_checkpoint_preserved(self):
        self.root.mkdir()
        checkpoint = self.root / 'model_0.pt'
        checkpoint.write_bytes(b'old checkpoint')
        path = self.create()
        self.assertEqual(path.name, '2026-12-13_14-00-00Z_env2048_seed42')
        self.assertTrue(path.is_dir())
        self.assertEqual(checkpoint.read_bytes(), b'old checkpoint')

    def test_custom_name_and_collision(self):
        first = self.create(run_name='residual_v1')
        second = self.create(run_name='residual_v1')
        self.assertEqual(first.name, '2026-12-13_14-00-00Z_residual_v1')
        self.assertEqual(second.name, first.name + '_01')
        self.assertTrue(first.is_dir() and second.is_dir())

    def test_invalid_names(self):
        for name in ('', '../escape', '/absolute', 'with spaces', '.hidden', 'a'*101):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.create(run_name=name)
        self.assertFalse(self.root.exists())

    def test_nontraining_modes_use_exact_path(self):
        for mode in ('smoke', 'pd', 'eval'):
            path = self.root / mode
            self.assertEqual(create_run_directory(path, mode, 8, 42), path)
            with self.assertRaises(FileExistsError):
                create_run_directory(path, mode, 8, 42)
            with self.assertRaises(ValueError):
                create_run_directory(path, mode, 8, 42, run_name='name')
            with self.assertRaises(ValueError):
                create_run_directory(path, mode, 8, 42, exact_output=True)

    def test_legacy_exact_training_path(self):
        self.assertEqual(self.create(exact_output=True), self.root)
        with self.assertRaises(FileExistsError):
            self.create(exact_output=True)
        with self.assertRaises(ValueError):
            self.create(run_name='name', exact_output=True)


if __name__ == '__main__':
    unittest.main()

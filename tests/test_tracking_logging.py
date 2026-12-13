import json
import unittest
from unittest.mock import Mock

from humanoid_il.motion.tracking import TrackingRunConfig, ppo_config
from humanoid_il.scripts.motion.train_tracking import train_with_logging


class TrackingLoggingTests(unittest.TestCase):
    def test_default_and_wandb_config(self):
        default = ppo_config()
        self.assertEqual(default['logger'], 'tensorboard')
        cfg = ppo_config('wandb', 'test-project')
        self.assertEqual(cfg['logger'], 'wandb')
        self.assertEqual(cfg['wandb_project'], 'test-project')
        self.assertEqual(cfg['algorithm'], default['algorithm'])
        self.assertEqual(cfg['policy'], default['policy'])
        self.assertEqual(cfg['num_steps_per_env'], 24)
        with self.assertRaises(ValueError):
            ppo_config('invalid')
        with self.assertRaises(ValueError):
            ppo_config('wandb', ' ')

    def test_env_config_adapter(self):
        cfg = TrackingRunConfig({'num_envs': 32, 'mode': 'train'})
        self.assertIsInstance(cfg, dict)
        self.assertEqual(cfg.to_dict(), dict(cfg))
        self.assertEqual(json.loads(json.dumps(cfg)), dict(cfg))
        self.assertIsNot(cfg.to_dict(), cfg)

    def test_training_cleanup(self):
        runner, wandb = Mock(), Mock()
        train_with_logging(runner, 2, wandb)
        runner.learn.assert_called_once_with(num_learning_iterations=2, init_at_random_ep_len=False)
        runner.writer.close.assert_called_once()
        wandb.finish.assert_called_once()

    def test_cleanup_after_error(self):
        runner, wandb = Mock(), Mock()
        runner.writer = None
        runner.learn.side_effect = RuntimeError('test failure')
        with self.assertRaisesRegex(RuntimeError, 'test failure'):
            train_with_logging(runner, 2, wandb)
        wandb.finish.assert_called_once()

    def test_tensorboard_cleanup(self):
        runner = Mock()
        train_with_logging(runner, 2)
        runner.writer.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()

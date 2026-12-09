import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from humanoid_il.utils.logger import ExperimentLogger, logging_config


class TestExperimentLogger(unittest.TestCase):
    def test_config(self):
        self.assertEqual(logging_config({'tensorboard': False})['backend'], 'none')
        self.assertEqual(logging_config({'tensorboard': True})['backend'], 'tensorboard')
        self.assertEqual(logging_config({'logging': {'backend': 'both'}})['backend'], 'both')
        for cfg in ({'logging': {'backend': 'invalid'}}, {'logging': {'log_interval': 0}},
                    {'logging': {'mode': 'invalid'}}, {'logging': {}, 'tensorboard': True}):
            with self.assertRaises(ValueError):
                logging_config(cfg)

    def test_disabled(self):
        logger = ExperimentLogger(logging_config({'logging': {'backend': 'none'}}), '.', {})
        self.assertFalse(logger.enabled)
        logger.log({'validation/mse': 1.0}, axis='epoch', index=0)
        logger.close()

    def test_wandb_and_tensorboard(self):
        wb, tb = Mock(), Mock()
        run = wb.init.return_value
        run.id, run.url = 'test-id', 'https://example.com/run'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'wandb': wb, 'torch.utils.tensorboard': tb}):
            logger = ExperimentLogger(logging_config({'logging': {'backend': 'both'}}), Path(tmp), {'seed': 42})
            logger.log({'validation/mse': 1.0, 'validation/skill_vs_mean': None}, axis='epoch', index=0)
            logger.log({'step/mse': 0.5}, axis='global_step', index=10)
            logger.log({'validation/mse': 0.4}, axis='epoch', index=1)
            logger.flush()
            logger.close()
            run.define_metric.assert_any_call('step/*', step_metric='global_step')
            run.define_metric.assert_any_call('validation/*', step_metric='epoch')
            run.log.assert_any_call({'epoch': 0, 'validation/mse': 1.0})
            run.log.assert_any_call({'global_step': 10, 'step/mse': 0.5})
            run.log.assert_any_call({'epoch': 1, 'validation/mse': 0.4})
            tb.SummaryWriter.return_value.add_scalar.assert_any_call('step/mse', 0.5, 10)
            tb.SummaryWriter.return_value.close.assert_called_once()
            run.finish.assert_called_once_with(exit_code=0)
            self.assertFalse(wb.init.call_args.kwargs['save_code'])
            wb.Settings.assert_called_once_with(disable_git=True, disable_code=True)

    def test_failed_run(self):
        wb = Mock()
        with patch.dict(sys.modules, {'wandb': wb}):
            logger = ExperimentLogger(logging_config({'logging': {'backend': 'wandb'}}), '.', {})
            logger.close(success=False)
            wb.init.return_value.finish.assert_called_once_with(exit_code=1)


if __name__ == '__main__':
    unittest.main()

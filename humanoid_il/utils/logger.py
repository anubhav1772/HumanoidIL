"""Optional experiment logging; training artifacts remain local and independent."""
from pathlib import Path

BACKENDS = ('wandb', 'tensorboard', 'both', 'none')
DEFAULTS = dict(backend='tensorboard', project='HumanoidIL', entity=None,
                group='g1_behavior_cloning', mode='online', log_interval=10)


def logging_config(cfg):
    """Resolve new configuration or the legacy tensorboard boolean."""
    if 'logging' not in cfg:
        enabled = cfg.get('tensorboard', True)
        if type(enabled) is not bool:
            raise ValueError('tensorboard must be boolean')
        return {**DEFAULTS, 'backend': 'tensorboard' if enabled else 'none'}
    if 'tensorboard' in cfg:
        raise ValueError('Use logging.backend instead of the legacy tensorboard key')
    options = cfg['logging']
    if not isinstance(options, dict) or set(options) - set(DEFAULTS):
        raise ValueError('Invalid logging configuration keys')
    options = {**DEFAULTS, **options}
    if options['backend'] not in BACKENDS:
        raise ValueError(f'logging.backend must be one of {BACKENDS}')
    if options['mode'] not in ('online', 'offline'):
        raise ValueError('logging.mode must be online or offline')
    if type(options['log_interval']) is not int or options['log_interval'] < 1:
        raise ValueError('logging.log_interval must be a positive integer')
    for key in ('project', 'group', 'entity'):
        if options[key] is None and key != 'project':
            continue
        if not isinstance(options[key], str) or not options[key].strip():
            raise ValueError(f'Invalid logging.{key}')
    return options


class ExperimentLogger:
    def __init__(self, options, output, config):
        self.options = options
        self.writer = None
        self.run = None
        output = Path(output)
        backend = options['backend']
        try:
            if backend in ('wandb', 'both'):
                import wandb
                self.run = wandb.init(project=options['project'], entity=options['entity'], group=options['group'],
                                      name=output.name, mode=options['mode'], dir=str(output.resolve()),
                                      config=config, save_code=False,
                                      settings=wandb.Settings(disable_git=True, disable_code=True))
                self.run.define_metric('global_step')
                self.run.define_metric('epoch')
                self.run.define_metric('step/*', step_metric='global_step')
                for prefix in ('train_online', 'validation', 'train_online_joint_rmse', 'validation_joint_rmse', 'optimization'):
                    self.run.define_metric(f'{prefix}/*', step_metric='epoch')
            if backend in ('tensorboard', 'both'):
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(output/'tensorboard'))
        except BaseException:
            self.close(success=False)
            raise

    @property
    def enabled(self):
        return self.writer is not None or self.run is not None

    @property
    def metadata(self):
        return {'backend': self.options['backend'], 'wandb_run_id': self.run.id if self.run else None,
                'wandb_url': self.run.url if self.run else None}

    def log(self, metrics, *, axis, index):
        if axis not in ('epoch', 'global_step'):
            raise ValueError('Unknown logging axis')
        values = {k: float(v) for k, v in metrics.items() if v is not None}
        if self.writer is not None:
            for key, value in values.items():
                self.writer.add_scalar(key, value, index)
        if self.run is not None:
            # Custom axes avoid conflicting explicit W&B step numbers.
            self.run.log({axis: index, **values})

    def flush(self):
        if self.writer is not None:
            self.writer.flush()

    def close(self, success=True):
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            if self.run is not None:
                self.run.finish(exit_code=0 if success else 1)

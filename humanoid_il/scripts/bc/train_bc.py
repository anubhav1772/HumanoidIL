"""Train the deterministic BC student entirely offline."""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from humanoid_il.algorithms import BehaviorCloning, ImitationMetrics, evaluate
from humanoid_il.dataset.expert_dataset import ExpertDataset
from humanoid_il.utils.logger import BACKENDS, ExperimentLogger, logging_config
from .common import (atomic_checkpoint, build_model, dataset_contract, loader, seed_everything,
                     training_statistics, validate_config, write_joint_csv, write_json)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def metric_scalars(prefix, metrics, joints):
    values = {f'{prefix}/{k}': v for k, v in metrics.items()
              if k != 'samples' and not k.startswith('joint_') and v is not None}
    values.update({f'{prefix}_joint_rmse/{joint}': metrics['joint_rmse'][i] for i, joint in enumerate(joints)})
    return values


def train(cfg, output):
    cfg = dict(cfg)
    cfg['logging'] = logging_config(cfg)
    cfg.pop('tensorboard', None)
    validate_config(cfg)
    root, output = Path(cfg['dataset_root']), Path(output)
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError('Output must be outside the processed dataset')
    if output.exists():
        raise FileExistsError(f'Choose a new run directory: {output}')
    device = torch.device(cfg['device'])
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError(f'Unsupported or unavailable device: {device}')
    seed_everything(cfg['seed'])
    # Explicit FP32; disable TF32 approximation in the initial numerical baseline.
    torch.set_float32_matmul_precision('highest')
    contract = dataset_contract(root)
    train_set = ExpertDataset(root/'train', max_samples=cfg['max_samples'], seed=cfg['seed'])
    val_set = ExpertDataset(root/'validation', max_samples=cfg['validation_max_samples'], seed=cfg['seed'])
    joints = contract['source_contract']['action_joint_names']
    print(f'Train: {len(train_set):,}/{train_set.count:,} | Validation: {len(val_set):,}/{val_set.count:,}', flush=True)
    print('Computing constant-action baseline and loading normalization...', flush=True)
    mean_action, mean, variance = training_statistics(train_set, fit_obs=cfg['normalization_scope'] == 'subset_train')
    model = build_model(cfg, train_set, mean, variance).to(device)
    bc = BehaviorCloning(model, cfg['learning_rate'], cfg['weight_decay'], cfg['max_grad_norm'])
    train_loader = loader(train_set, cfg['batch_size'], device, cfg['num_workers'], shuffle=True, seed=cfg['seed'])
    val_loader = loader(val_set, cfg['batch_size'], device, cfg['num_workers'], seed=cfg['seed'])
    mean_action = mean_action.to(device)
    output.mkdir(parents=True, exist_ok=False)
    (output/'checkpoints').mkdir()
    info = dict(config=cfg, dataset_contract=contract, training_samples=len(train_set), validation_samples=len(val_set),
                normalization_samples=train_set.count if cfg['normalization_scope'] == 'full_train' else len(train_set),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                torch_version=str(torch.__version__), device=str(device),
                device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
    # Keep full provenance local; send only config and scalar experiment metadata.
    remote_config = {k: v for k, v in cfg.items() if k != 'dataset_root'}
    remote_config.update({k: info[k] for k in ('training_samples', 'validation_samples', 'normalization_samples', 'trainable_parameters')})
    remote_config['dataset_version'] = root.name
    remote_config['normalization_sha256'] = contract['normalization_sha256']
    logger = ExperimentLogger(cfg['logging'], output, remote_config)
    success = False
    best_mse, best_epoch, global_step = float('inf'), None, 0
    print(f"Device: {device} | Trainable parameters: {info['trainable_parameters']:,} | Batches/epoch: {len(train_loader):,}", flush=True)
    try:
        info['tracking'] = logger.metadata
        write_json(output/'run.json', info)
        initial = evaluate(model, val_loader, device, mean_action)
        write_json(output/'initial_validation.json', initial)
        logger.log(metric_scalars('validation', initial, joints), axis='epoch', index=0)
        print(f"Initial validation MSE: {initial['mse']:.6f} | Zero: {initial['zero_mse']:.6f} | Train-mean baseline: {initial['mean_mse']:.6f}", flush=True)
        for epoch in range(1, cfg['epochs']+1):
            metrics = ImitationMetrics(model.action_dim, device, mean_action)
            grad_sum = torch.zeros((), device=device, dtype=torch.float64)
            grad_max = torch.zeros_like(grad_sum)
            clipped = torch.zeros((), device=device, dtype=torch.int64)
            sync(device)
            start = time.perf_counter()
            for batch, (obs, target) in enumerate(train_loader, 1):
                obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)
                prediction, loss, grad_norm = bc.update(obs, target)
                metrics.update(prediction, target)
                grad_sum += grad_norm
                grad_max = torch.maximum(grad_max, grad_norm)
                clipped += (grad_norm > cfg['max_grad_norm']).long()
                global_step += 1
                if batch == 1 or batch % 100 == 0:
                    print(f'Epoch {epoch:03d} | Batch {batch:,}/{len(train_loader):,} | MSE {loss.item():.6f} | Grad {grad_norm.item():.4f}', flush=True)
                if logger.enabled and (global_step == 1 or global_step % cfg['logging']['log_interval'] == 0):
                    logger.log({'step/mse': loss.item(), 'step/grad_norm': grad_norm.item()}, axis='global_step', index=global_step)
            sync(device)
            train_seconds = time.perf_counter()-start
            train_metrics = metrics.result()
            val_start = time.perf_counter()
            val_metrics = evaluate(model, val_loader, device, mean_action)
            sync(device)
            val_seconds = time.perf_counter()-val_start
            record = dict(epoch=epoch, global_step=global_step, train_online=train_metrics, validation=val_metrics,
                          grad_norm_mean=grad_sum.item()/len(train_loader), grad_norm_max=grad_max.item(),
                          clipped_batch_fraction=clipped.item()/len(train_loader), learning_rate=bc.optimizer.param_groups[0]['lr'],
                          train_seconds=train_seconds, validation_seconds=val_seconds, samples_per_second=len(train_set)/train_seconds)
            with (output/'history.jsonl').open('a') as f:
                f.write(json.dumps(record, allow_nan=False)+'\n')
            scalars = metric_scalars('train_online', train_metrics, joints)
            scalars.update(metric_scalars('validation', val_metrics, joints))
            scalars.update({f'optimization/{k}': v for k, v in record.items()
                            if k not in ('epoch', 'global_step', 'train_online', 'validation')})
            improved = val_metrics['mse'] < best_mse
            if improved:
                best_mse, best_epoch = val_metrics['mse'], epoch
            state = dict(format='humanoidil_bc_checkpoint_v1', architecture=dict(obs_dim=model.obs_dim, action_dim=model.action_dim, hidden_dims=cfg['hidden_dims']),
                         model=model.state_dict(), optimizer=bc.optimizer.state_dict(), config=cfg, dataset_contract=contract,
                         mean_action=mean_action.detach().cpu(), epoch=epoch, global_step=global_step,
                         validation=val_metrics, best_epoch=best_epoch, best_validation_mse=best_mse)
            atomic_checkpoint(output/'checkpoints'/'last.pt', state)
            if improved:
                atomic_checkpoint(output/'checkpoints'/'best.pt', state)
                write_json(output/'best_validation.json', val_metrics)
                write_joint_csv(output/'best_validation_joints.csv', val_metrics, joints)
            print(f"Epoch {epoch:03d}/{cfg['epochs']} | Train online MSE {train_metrics['mse']:.6f} | Val MSE {val_metrics['mse']:.6f} | Val RMSE {val_metrics['rmse']:.6f} | {record['samples_per_second']:,.0f} samples/s | Best epoch {best_epoch}", flush=True)
            scalars['optimization/best_validation_mse'] = best_mse
            logger.log(scalars, axis='epoch', index=epoch)
            logger.flush()
        write_json(output/'summary.json', dict(status='complete', epochs=cfg['epochs'], best_epoch=best_epoch,
                   best_validation_mse=best_mse, initial_validation_mse=initial['mse'],
                   validation_is_subset=val_set.indices is not None,
                   limitation='Offline imitation metrics do not establish closed-loop stability or tracking.'))
        success = True
    finally:
        logger.close(success=success)
    print(f'Finished. Best checkpoint: {output}/checkpoints/best.pt', flush=True)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset-root')
    p.add_argument('--device')
    p.add_argument('--seed', type=int)
    p.add_argument('--max-samples', type=int)
    p.add_argument('--validation-max-samples', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--num-workers', type=int)
    p.add_argument('--normalization-scope', choices=['full_train', 'subset_train'])
    p.add_argument('--logger', choices=BACKENDS, help='Override logging.backend')
    p.add_argument('--wandb-mode', choices=['online', 'offline'])
    p.add_argument('--no-tensorboard', action='store_true', help='Legacy flag: disable TensorBoard only')
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    required = {'dataset_root', 'seed', 'device', 'hidden_dims', 'normalization_eps', 'normalization_scope', 'max_samples', 'validation_max_samples', 'batch_size', 'num_workers', 'learning_rate', 'weight_decay', 'max_grad_norm', 'epochs'}
    if not isinstance(cfg, dict) or not required <= set(cfg) or set(cfg) - required - {'logging', 'tensorboard'}:
        raise ValueError('Configuration keys must match configs/bc/g1_mlp.yaml')
    cfg.update({k: v for k, v in vars(args).items() if k in required and v is not None})
    options = logging_config(cfg)
    if args.logger is not None:
        options['backend'] = args.logger
    if args.wandb_mode is not None:
        options['mode'] = args.wandb_mode
    if args.no_tensorboard:
        options['backend'] = {'tensorboard': 'none', 'both': 'wandb'}.get(options['backend'], options['backend'])
    cfg.pop('tensorboard', None)
    cfg['logging'] = options
    train(cfg, args.output)


if __name__ == '__main__':
    main()

"""Fine-tune BC on original demonstrations plus all completed DAgger rounds."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from humanoid_il.algorithms import BehaviorCloning, ImitationMetrics, evaluate
from humanoid_il.dataset.dagger_dataset import DaggerDataset, file_hash, validate_lineage, write_manifest
from humanoid_il.dataset.expert_dataset import ExpertDataset
from humanoid_il.scripts.bc.common import atomic_checkpoint, dataset_contract, loader, restore_model, seed_everything, write_joint_csv
from humanoid_il.utils.logger import ExperimentLogger, logging_config


def train(args):
    if min(args.iteration, args.updates, args.batch_size, args.val_interval) < 1 or args.num_workers < 0 or args.seed < 0 or args.seed >= 2**32:
        raise ValueError('Invalid training settings')
    if not math.isfinite(args.label_max_abs) or args.label_max_abs <= 0:
        raise ValueError('Invalid label limit')
    if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve()) for p in [args.dataset_root, *args.rounds]):
        raise ValueError('Output must be a fresh directory outside all input datasets')
    seed_everything(args.seed)
    torch.set_float32_matmul_precision('highest')
    device = torch.device(args.device)
    model, parent = restore_model(args.student_checkpoint, device)
    contract = dataset_contract(args.dataset_root)
    if contract != parent['dataset_contract']:
        raise ValueError('Original dataset contract differs from student checkpoint')
    if parent['config'].get('max_samples') is not None:
        raise ValueError('This initial protocol requires a full-data BC parent checkpoint')
    method = 'continued_bc' if args.control else 'dagger'
    original = ExpertDataset(args.dataset_root/'train')
    validation = ExpertDataset(args.dataset_root/'validation')
    rounds = [DaggerDataset(path, contract) for path in args.rounds]
    parent_hash = file_hash(args.student_checkpoint)
    hashes = validate_lineage(rounds, parent, parent_hash, method, args.iteration)
    for r in rounds:
        if r.meta['expert_checkpoint_sha256'] != contract['source_contract']['checkpoint_sha256']:
            raise ValueError('Round expert does not match the original teacher')
        # Reject an entire input round if invalid; no silent clipping or row dropping.
        r.validate_labels(min(args.label_max_abs, float(r.meta['raw_action_limit'])))
    aggregate = ConcatDataset([original, *rounds]) if rounds else original
    if len(aggregate) < args.batch_size:
        raise ValueError('Batch size exceeds aggregate size')
    train_loader = DataLoader(aggregate, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                              persistent_workers=args.num_workers > 0, generator=torch.Generator().manual_seed(args.seed))
    val_loader = loader(validation, args.batch_size, device, args.num_workers, seed=args.seed)
    # Keep the same original-training mean-action reference for comparisons with BC-Full.
    mean_action = parent['mean_action'].to(device)
    bc = BehaviorCloning(model, args.learning_rate, args.weight_decay, args.max_grad_norm)
    frozen = {name: value.detach().clone() for name, value in model.normalizer.named_buffers()}
    cfg = dict(parent['config'])
    cfg.update(max_samples=None, validation_max_samples=None, epochs=None, dataset_root=str(args.dataset_root), seed=args.seed,
               device=args.device, batch_size=args.batch_size, num_workers=args.num_workers,
               learning_rate=args.learning_rate, weight_decay=args.weight_decay, max_grad_norm=args.max_grad_norm)
    cfg['logging'] = logging_config(cfg)
    cfg.pop('tensorboard', None)
    cfg['logging'].update(backend=args.logger, group='g1_dagger' if not args.control else 'g1_continued_bc', mode=args.wandb_mode)
    lineage = dict(method=method, iteration=args.iteration, parent_checkpoint_sha256=parent_hash,
                   round_metadata_hashes=hashes, round_paths=[str(p) for p in args.rounds],
                   original_samples=len(original), dagger_samples=sum(map(len, rounds)), aggregate_samples=len(aggregate),
                   requested_updates=args.updates, batch_size=args.batch_size, learning_rate=args.learning_rate,
                   label_max_abs=args.label_max_abs, optimizer_reset=True, selection='last_fixed_budget',
                   baseline_mean='original_bc_training_mean', normalization='frozen_parent')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output/'checkpoints').mkdir()
    run = dict(status='running', config=cfg, dataset_contract=contract, dagger=lineage, student_checkpoint=str(args.student_checkpoint))
    write_manifest(output/'run.json', run)
    log = None
    success = False
    try:
        log = ExperimentLogger(cfg['logging'], output, {**{k: v for k, v in lineage.items() if k != 'round_paths'}, 'seed': args.seed})
        run['tracking'] = log.metadata
        write_manifest(output/'run.json', run)
        initial = evaluate(model, val_loader, device, mean_action)
        write_manifest(output/'initial_validation.json', initial)
        log.log({'validation/mse': initial['mse'], 'validation/rmse': initial['rmse']}, axis='epoch', index=0)
        print(f'{method} iteration={args.iteration} original={len(original):,} new_total={lineage["dagger_samples"]:,} '
              f'aggregate={len(aggregate):,} initial_validation_mse={initial["mse"]:.6f}', flush=True)
        iterator = iter(train_loader)
        metrics = ImitationMetrics(model.action_dim, device, mean_action)
        best_mse = float('inf')
        presentations = 0
        for step in range(1, args.updates+1):
            try:
                obs, target = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                obs, target = next(iterator)
            obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)
            prediction, loss, grad = bc.update(obs, target)
            metrics.update(prediction, target)
            presentations += target.shape[0]
            if step == 1 or step % cfg['logging']['log_interval'] == 0:
                log.log({'step/mse': loss.item(), 'step/grad_norm': grad.item()}, axis='global_step', index=step)
            if step % args.val_interval == 0 or step == args.updates:
                val = evaluate(model, val_loader, device, mean_action)
                train_metrics = metrics.result()
                metrics = ImitationMetrics(model.action_dim, device, mean_action)
                for name, value in model.normalizer.named_buffers():
                    if not torch.equal(value, frozen[name]):
                        raise RuntimeError('Frozen observation normalization changed')
                record = dict(global_step=step, sample_presentations=presentations, train_online=train_metrics, validation=val)
                with (output/'history.jsonl').open('a') as f:
                    f.write(json.dumps(record, allow_nan=False)+'\n')
                # Original format: directly playable with existing play_bc.py and compare_bc.py.
                state = dict(format='humanoidil_bc_checkpoint_v1', architecture=parent['architecture'], model=model.state_dict(),
                             optimizer=bc.optimizer.state_dict(), config=cfg, dataset_contract=contract, mean_action=mean_action.cpu(),
                             epoch=args.iteration, global_step=step, validation=val, dagger={**lineage, 'completed_updates': step,
                             'sample_presentations': presentations})
                atomic_checkpoint(output/'checkpoints'/'last.pt', state)
                if val['mse'] < best_mse:
                    best_mse = val['mse']
                    atomic_checkpoint(output/'checkpoints'/'best_offline.pt', state)
                log.log({'train_online/mse': train_metrics['mse'], 'validation/mse': val['mse'],
                         'validation/rmse': val['rmse'], 'optimization/sample_presentations': presentations}, axis='epoch', index=step)
                log.flush()
                print(f'update={step}/{args.updates} train_mse={train_metrics["mse"]:.6f} val_mse={val["mse"]:.6f}', flush=True)
        write_manifest(output/'validation.json', val)
        write_joint_csv(output/'validation_joints.csv', val, contract['source_contract']['action_joint_names'])
        run.update(status='complete', final_validation_mse=val['mse'], best_offline_mse=best_mse, completed_updates=args.updates,
                   sample_presentations=presentations)
        success = True
    finally:
        if not success:
            run['status'] = 'failed'
        write_manifest(output/'run.json', run)
        if log is not None:
            log.close(success=success)
    print(f'Finished. Fixed-budget checkpoint: {output}/checkpoints/last.pt', flush=True)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student-checkpoint', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, default=Path('datasets/processed/g1_expert_v1'))
    p.add_argument('--rounds', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iteration', type=int, required=True)
    p.add_argument('--control', action='store_true', help='Continue supervised BC on original data only')
    p.add_argument('--updates', type=int, default=2500)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--val-interval', type=int, default=500)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--label-max-abs', type=float, default=100.0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--logger', choices=['wandb', 'tensorboard', 'both', 'none'], default='wandb')
    p.add_argument('--wandb-mode', choices=['online', 'offline'], default='online')
    train(p.parse_args())


if __name__ == '__main__':
    main()

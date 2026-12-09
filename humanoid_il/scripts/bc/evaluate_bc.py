"""Evaluate a saved BC policy without changing its parameters or normalization."""
import argparse
from pathlib import Path

import torch

from humanoid_il.algorithms import evaluate
from humanoid_il.dataset.expert_dataset import ExpertDataset
from .common import dataset_contract, loader, restore_model, write_joint_csv, write_json


def evaluate_checkpoint(checkpoint, root, split, output, device='cuda:0', batch_size=4096, num_workers=0):
    root, output = Path(root), Path(output)
    if output.exists() or output.resolve().is_relative_to(root.resolve()):
        raise ValueError('Evaluation output must be a new directory outside dataset root')
    if split not in ('train', 'validation', 'test') or batch_size < 1 or num_workers < 0:
        raise ValueError('Invalid evaluation configuration')
    device = torch.device(device)
    torch.set_float32_matmul_precision('highest')
    model, state = restore_model(checkpoint, device)
    contract = dataset_contract(root)
    if contract != state['dataset_contract']:
        raise ValueError('Dataset provenance differs from the training checkpoint')
    cfg = state['config']
    # Training evaluation uses exactly the fitted subset. Holdouts use every row.
    dataset = ExpertDataset(root/split, max_samples=cfg['max_samples'] if split == 'train' else None, seed=cfg['seed'])
    result = evaluate(model, loader(dataset, batch_size, device, num_workers), device, state['mean_action'])
    joints = contract['source_contract']['action_joint_names']
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'metrics.json', dict(split=split, checkpoint=str(checkpoint), checkpoint_epoch=state['epoch'], dataset_contract=contract, metrics=result))
    write_joint_csv(output/'joint_metrics.csv', result, joints)
    print(f"{split}: {result['samples']:,} samples | MSE {result['mse']:.6f} | RMSE {result['rmse']:.6f} | MAE {result['mae']:.6f}")
    print(f"Zero MSE {result['zero_mse']:.6f} | Train-mean MSE {result['mean_mse']:.6f} | Skill vs mean {result['skill_vs_mean']}")
    print('Largest joint RMSE:')
    for j in sorted(range(len(joints)), key=lambda i: result['joint_rmse'][i], reverse=True)[:5]:
        print(f'  {joints[j]}: {result["joint_rmse"][j]:.6f}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'validation', 'test'], default='validation')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--num-workers', type=int, default=0)
    a = p.parse_args()
    evaluate_checkpoint(a.checkpoint, a.dataset_root, a.split, a.output, a.device, a.batch_size, a.num_workers)


if __name__ == '__main__':
    main()

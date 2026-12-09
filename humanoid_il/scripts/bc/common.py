"""Shared offline BC I/O, dataset contracts and reproducibility utilities."""
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from humanoid_il.dataset.expert_dataset import ExpertDataset
from humanoid_il.models import MLPPolicy, ObservationNormalizer
from humanoid_il.utils.logger import logging_config


COMPATIBILITY = ('task', 'obs_dim', 'action_dim', 'policy_dt', 'history_length',
                 'checkpoint_sha256', 'observation_joint_names', 'action_joint_names', 'action_scale')


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_config(cfg):
    positive_int = ('batch_size', 'epochs')
    for key in positive_int:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('num_workers', 'seed'):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if cfg['seed'] >= 2**32:
        raise ValueError('seed must be less than 2**32')
    for key in ('max_samples', 'validation_max_samples'):
        if cfg[key] is not None and (type(cfg[key]) is not int or cfg[key] < 1):
            raise ValueError(f'{key} must be null or a positive integer')
    for key in ('normalization_eps', 'learning_rate', 'max_grad_norm', 'weight_decay'):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (value == 0 and key != 'weight_decay'):
            raise ValueError(f'Invalid {key}')
    if cfg['normalization_scope'] not in ('full_train', 'subset_train'):
        raise ValueError('normalization_scope must be full_train or subset_train')
    logging_config(cfg)
    if not isinstance(cfg['hidden_dims'], list) or not cfg['hidden_dims'] or any(type(d) is not int or d <= 0 for d in cfg['hidden_dims']):
        raise ValueError('hidden_dims must be a nonempty list of positive integers')


def dataset_contract(root):
    root = Path(root)
    datasets = {s: ExpertDataset(root/s) for s in ('train', 'validation', 'test')}
    metas = {s: d.metadata['source_metadata'] for s, d in datasets.items()}
    ref = metas['train']
    for s, d in datasets.items():
        if d.metadata['split'] != s or any(metas[s][k] != ref[k] for k in COMPATIBILITY):
            raise ValueError(f'{s}: incompatible split or source contract')
    if len({m['run_id'] for m in metas.values()}) != 3:
        raise ValueError('Train/validation/test must have distinct source run IDs')
    if len(ref['action_joint_names']) != ref['action_dim'] or len(set(ref['action_joint_names'])) != ref['action_dim']:
        raise ValueError('Invalid action joint names')
    return dict(split_metadata_sha256={s: sha256(root/s/'metadata.json') for s in datasets},
                normalization_sha256=sha256(root/'normalization.npz'),
                source_contract={k: ref[k] for k in COMPATIBILITY},
                run_ids={s: m['run_id'] for s, m in metas.items()})


def loader(dataset, batch_size, device, num_workers=0, shuffle=False, seed=42):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                      num_workers=num_workers, pin_memory=device.type == 'cuda',
                      persistent_workers=num_workers > 0, generator=torch.Generator().manual_seed(seed))


def training_statistics(dataset, fit_obs=False, chunk_size=4096):
    """Mean label for the exact training subset, optional stable subset moments.

    Sort selected row indices for this one-time scan to reduce random disk I/O.
    Never inspect validation or test values here.
    """
    actions = np.load(dataset.directory/'expert_actions.npy', mmap_mode='r', allow_pickle=False)
    obs = np.load(dataset.directory/'observations.npy', mmap_mode='r', allow_pickle=False) if fit_obs else None
    indices = None if dataset.indices is None else np.sort(dataset.indices)
    action_sum = np.zeros(dataset.action_dim, dtype=np.float64)
    mean = np.zeros(dataset.obs_dim, dtype=np.float64)
    m2 = np.zeros_like(mean)
    n = 0
    for start in range(0, len(dataset), chunk_size):
        stop = min(start+chunk_size, len(dataset))
        ix = slice(start, stop) if indices is None else indices[start:stop]
        a = actions[ix]
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite training labels')
        action_sum += a.sum(axis=0, dtype=np.float64)
        k = len(a)
        if fit_obs:
            x = obs[ix].astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite training observations')
            bmean = x.mean(axis=0)
            delta = bmean - mean
            centered = x - bmean
            m2 += np.einsum('ij,ij->j', centered, centered) + delta**2 * n*k/(n+k)
            mean += delta*k/(n+k)
        n += k
    return torch.from_numpy((action_sum/n).astype(np.float32)), mean, m2/n


def build_model(cfg, dataset, mean, variance):
    if cfg['normalization_scope'] == 'subset_train':
        norm = ObservationNormalizer(mean, variance, eps=cfg['normalization_eps'])
    else:
        norm = ObservationNormalizer.from_npz(Path(cfg['dataset_root'])/'normalization.npz', expected_dim=dataset.obs_dim,
                                             expected_count=dataset.count, eps=cfg['normalization_eps'])
    return MLPPolicy(norm, action_dim=dataset.action_dim, hidden_dims=tuple(cfg['hidden_dims']))


def atomic_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def restore_model(checkpoint, device):
    # Plain tensors, primitives and containers only. No arbitrary pickle loading.
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['format'] != 'humanoidil_bc_checkpoint_v1':
        raise ValueError('Unexpected checkpoint format')
    arch = state['architecture']
    model = MLPPolicy(ObservationNormalizer(torch.zeros(arch['obs_dim']), torch.ones(arch['obs_dim'])),
                      action_dim=arch['action_dim'], hidden_dims=tuple(arch['hidden_dims']))
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval(), state


def write_joint_csv(path, result, joint_names):
    columns = ('mse', 'rmse', 'mae', 'max_abs_error', 'zero_mse', 'mean_mse')
    with Path(path).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['joint', *columns, 'skill_vs_mean'])
        for i, name in enumerate(joint_names):
            baseline = result['joint_mean_mse'][i]
            writer.writerow([name, *(result[f'joint_{k}'][i] for k in columns),
                             1-result['joint_mse'][i]/baseline if baseline > 0 else ''])

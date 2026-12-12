"""Disk-backed DAgger rounds: raw pre-step observations and expert labels."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import Dataset

FORMAT = 'humanoidil_dagger_npy_v1'


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def layout(obs_dim, action_dim):
    return {'observations': (np.float32, (obs_dim,)), 'expert_actions': (np.float32, (action_dim,)),
            'student_actions': (np.float32, (action_dim,)), 'executed_actions': (np.float32, (action_dim,)),
            'reward': (np.float32, ()), 'done': (np.bool_, ()), 'timeout': (np.bool_, ()),
            'teacher_control': (np.bool_, ()), 'episode_id': (np.int64, ()), 'episode_step': (np.int64, ()),
            'env_id': (np.int64, ())}


class RoundWriter:
    def __init__(self, directory, num_envs, steps, obs_dim, action_dim, metadata):
        if min(num_envs, steps, obs_dim, action_dim) <= 0:
            raise ValueError('Invalid collection dimensions')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.n, self.steps, self.count = num_envs, steps, 0
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.meta = dict(metadata, format=FORMAT, status='collecting', run_id=str(uuid4()),
                         num_envs=num_envs, requested_steps=steps, obs_dim=obs_dim, action_dim=action_dim, transitions=0)
        self.episode_id = np.arange(num_envs, dtype=np.int64)
        self.episode_step = np.zeros(num_envs, dtype=np.int64)
        self.next_episode = num_envs
        self.done_count = self.timeout_count = self.teacher_count = 0
        self.sse = self.expert_max = self.student_max = 0.0
        write_manifest(self.directory/'metadata.json', self.meta)
        self.arrays = {k: np.lib.format.open_memmap(self.directory/f'{k}.npy', mode='w+', dtype=dtype,
                      shape=(num_envs * steps, *shape)) for k, (dtype, shape) in layout(obs_dim, action_dim).items()}

    def append(self, obs, expert, student, executed, reward, done, timeout, teacher):
        if self.count >= self.n * self.steps:
            raise ValueError('Round is full')
        values = dict(observations=obs, expert_actions=expert, student_actions=student, executed_actions=executed,
                      reward=reward, done=done, timeout=timeout, teacher_control=teacher,
                      episode_id=self.episode_id, episode_step=self.episode_step, env_id=np.arange(self.n))
        checked = {}
        for key, (dtype, shape) in layout(self.obs_dim, self.action_dim).items():
            value = np.asarray(values[key])
            if value.shape != (self.n, *shape) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {key}: shape={value.shape}')
            if dtype == np.bool_ and not np.isin(value, [0, 1]).all():
                raise ValueError(f'Invalid boolean field {key}')
            checked[key] = value.astype(dtype, copy=False)
        if np.any(checked['timeout'] & ~checked['done']):
            raise ValueError('Timeout must imply done')
        expected = np.where(checked['teacher_control'][:, None], checked['expert_actions'], checked['student_actions'])
        if not np.array_equal(checked['executed_actions'], expected):
            raise ValueError('Executed actions do not match per-environment teacher mask')
        sl = slice(self.count, self.count + self.n)
        for key, value in checked.items():
            self.arrays[key][sl] = value
        self.count += self.n
        self.sse += float(np.square(checked['expert_actions'].astype(np.float64)-checked['student_actions']).sum())
        self.expert_max = max(self.expert_max, float(np.abs(expert).max()))
        self.student_max = max(self.student_max, float(np.abs(student).max()))
        mask = checked['done']
        n_done = int(mask.sum())
        self.done_count += n_done
        self.timeout_count += int(checked['timeout'].sum())
        self.teacher_count += int(checked['teacher_control'].sum())
        self.episode_step += 1
        self.episode_id[mask] = np.arange(self.next_episode, self.next_episode+n_done)
        self.episode_step[mask] = 0
        self.next_episode += n_done

    def finish(self, success):
        for array in self.arrays.values():
            array.flush()
        self.meta.update(status='complete' if success and self.count == self.n*self.steps else 'failed',
                         transitions=self.count, completed_steps=self.count//self.n, done_count=self.done_count,
                         timeout_count=self.timeout_count, premature_count=self.done_count-self.timeout_count,
                         teacher_control_count=self.teacher_count, teacher_fraction=self.teacher_count/self.count if self.count else None,
                         online_mse=self.sse/(self.count*self.action_dim) if self.count else None,
                         expert_max_raw_action=self.expert_max, student_max_raw_action=self.student_max)
        write_manifest(self.directory/'metadata.json', self.meta)
        self.arrays.clear()
        return self.meta


class DaggerDataset(Dataset):
    def __init__(self, directory, contract):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory/'metadata.json').read_text())
        m = self.meta
        if m.get('format') != FORMAT or m.get('status') != 'complete':
            raise ValueError(f'Incomplete or invalid DAgger round: {directory}')
        if m['dataset_contract'] != contract:
            raise ValueError('DAgger round does not match original BC dataset contract')
        self.count = m['transitions']
        source = contract['source_contract']
        self.obs_dim, self.action_dim = source['obs_dim'], source['action_dim']
        if self.count <= 0 or self.count != m['num_envs']*m['requested_steps'] or m['completed_steps'] != m['requested_steps']:
            raise ValueError('Invalid round length')
        for name, (dtype, shape) in layout(self.obs_dim, self.action_dim).items():
            array = np.load(self.directory/f'{name}.npy', mmap_mode='r', allow_pickle=False)
            if array.shape != (self.count, *shape) or array.dtype != dtype:
                raise ValueError(f'Invalid {name} shape/dtype')
        self._obs = self._actions = None

    def _open(self):
        if self._obs is None:
            self._obs = np.load(self.directory/'observations.npy', mmap_mode='r', allow_pickle=False)
            self._actions = np.load(self.directory/'expert_actions.npy', mmap_mode='r', allow_pickle=False)

    def validate_labels(self, max_abs, chunk=4096):
        self._open()
        for start in range(0, self.count, chunk):
            obs, action = self._obs[start:start+chunk], self._actions[start:start+chunk]
            if not np.isfinite(obs).all() or not np.isfinite(action).all() or np.abs(action).max() > max_abs:
                raise ValueError(f'Invalid or excessive expert label in {self.directory}, rows {start}:{start+len(action)}; inspect round, do not silently clip')

    def __getstate__(self):
        return {**self.__dict__, '_obs': None, '_actions': None}

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        self._open()
        return torch.from_numpy(self._obs[index].copy()), torch.from_numpy(self._actions[index].copy())


def validate_lineage(rounds, parent, parent_hash, method, iteration):
    """Require all previous rounds, in order, plus a fresh round collected by the parent."""
    previous = parent.get('dagger')
    if previous is None:
        if iteration != 1:
            raise ValueError('A BC checkpoint can only initialize iteration 1')
        prior_hashes = []
    else:
        if previous['method'] != method or previous['iteration'] != iteration-1:
            raise ValueError('Parent method/iteration mismatch')
        if previous['completed_updates'] != previous['requested_updates']:
            raise ValueError('Parent must be the completed fixed-budget checkpoint')
        prior_hashes = previous['round_metadata_hashes']
    hashes = [file_hash(r.directory/'metadata.json') for r in rounds]
    if method == 'dagger':
        if len(rounds) != iteration or hashes[:-1] != prior_hashes or len(set(hashes)) != len(hashes):
            raise ValueError('Supply each accumulated DAgger round exactly once, in order')
        if rounds[-1].meta['student_checkpoint_sha256'] != parent_hash:
            raise ValueError('Latest round was not collected using the parent policy')
        if [r.meta['iteration'] for r in rounds] != list(range(1, iteration+1)):
            raise ValueError('Round iteration mismatch')
        if len({r.meta['seed'] for r in rounds}) != len(rounds):
            raise ValueError('Use a distinct collection seed for each round')
    elif rounds or prior_hashes:
        raise ValueError('Continued BC must not consume DAgger rounds')
    return hashes

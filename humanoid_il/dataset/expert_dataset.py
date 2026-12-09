"""Read-only PyTorch dataset for prepared BC observations and raw expert actions."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ExpertDataset(Dataset):
    def __init__(self, directory, max_samples=None, seed=42):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory/'metadata.json').read_text())
        if self.metadata.get('status') != 'complete' or self.metadata.get('format') != 'humanoidil_bc_npy_v1':
            raise ValueError('Expected a complete prepared BC split')
        self.count = self.metadata['transitions']
        self.obs_dim = self.metadata['source_metadata']['obs_dim']
        self.action_dim = self.metadata['source_metadata']['action_dim']
        self.indices = None
        if max_samples is not None:
            if not 0 < max_samples <= self.count:
                raise ValueError('max_samples must be in [1, dataset size]')
            if max_samples < self.count:
                # Prefixes of the same permutation give nested uniformly sampled subsets.
                self.indices = np.random.default_rng(seed).permutation(self.count)[:max_samples].copy()
        self._observations = self._actions = None
        self._open()
        self._observations = self._actions = None

    def _open(self):
        if self._observations is not None:
            return
        obs = np.load(self.directory/'observations.npy', mmap_mode='r', allow_pickle=False)
        actions = np.load(self.directory/'expert_actions.npy', mmap_mode='r', allow_pickle=False)
        if obs.shape != (self.count, self.obs_dim) or actions.shape != (self.count, self.action_dim) or obs.dtype != np.float32 or actions.dtype != np.float32:
            raise ValueError('Prepared array shape or dtype mismatch')
        self._observations, self._actions = obs, actions

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_observations'] = state['_actions'] = None
        return state

    def __len__(self):
        return self.count if self.indices is None else len(self.indices)

    def __getitem__(self, index):
        self._open()
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        row = index if self.indices is None else self.indices[index]
        # Copy read-only memory-mapped rows before exposing them to PyTorch.
        return torch.from_numpy(self._observations[row].copy()), torch.from_numpy(self._actions[row].copy())

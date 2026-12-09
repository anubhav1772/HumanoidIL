"""Frozen feature-wise normalization for student policies."""
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn


class ObservationNormalizer(nn.Module):
    """Apply (x - mean) / sqrt(variance + eps) on the final dimension.

    Statistics are fixed buffers, not trainable parameters. Inputs must use
    the same feature ordering and scaling as the collected observations.
    """

    def __init__(self, mean, variance, eps=1e-6):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).detach().clone()
        variance = torch.as_tensor(variance, dtype=torch.float32).detach().clone()
        if mean.ndim != 1 or mean.numel() == 0 or variance.shape != mean.shape:
            raise ValueError("Expected nonempty, equally shaped 1-D mean and variance")
        if mean.device != variance.device:
            raise ValueError("Mean and variance must be on the same device")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        if not torch.isfinite(mean).all() or not torch.isfinite(variance).all() or (variance < 0).any():
            raise ValueError("Invalid normalization statistics")
        inv_std = torch.rsqrt(variance + eps)
        if not torch.isfinite(inv_std).all() or (inv_std <= 0).any():
            raise ValueError("Invalid inverse standard deviation; check eps and variance")
        self.obs_dim = mean.numel()
        self.register_buffer("mean", mean)
        self.register_buffer("inv_std", inv_std)

    @classmethod
    def from_npz(cls, path, expected_dim=None, expected_count=None, eps=1e-6):
        """Read the finalized preprocessing artifact, optionally checking size/count."""
        path = Path(path)
        if path.name == "normalization_raw_review.npz":
            raise ValueError("Use finalized preprocessing statistics, not raw review statistics")
        with np.load(path, allow_pickle=False) as data:
            mean, variance, count = data["mean"], data["variance"], data["count"]
            if count.shape != () or count.dtype.kind not in "iu" or int(count) <= 0:
                raise ValueError("Expected a positive integer normalization sample count")
            if expected_count is not None and int(count) != expected_count:
                raise ValueError(f"Normalization count {int(count)} != expected {expected_count}")
            if expected_dim is not None and mean.shape != (expected_dim,):
                raise ValueError(f"Normalization shape {mean.shape} != expected {(expected_dim,)}")
            return cls(mean, variance, eps=eps)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 0 or obs.size(-1) != self.obs_dim:
            raise ValueError("Incorrect observation dimension")
        return (obs - self.mean) * self.inv_std

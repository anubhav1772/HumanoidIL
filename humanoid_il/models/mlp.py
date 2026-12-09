"""Deterministic student policy for supervised imitation learning."""
from torch import nn
import torch

from .normalization import ObservationNormalizer


class MLPPolicy(nn.Module):
    """Map raw observation histories to raw expert actions in the stored order."""

    def __init__(self, normalizer: ObservationNormalizer, action_dim=29, hidden_dims=(512, 256, 128)):
        super().__init__()
        if not isinstance(action_dim, int) or action_dim <= 0:
            raise ValueError("action_dim must be a positive integer")
        if not hidden_dims or any(not isinstance(d, int) or d <= 0 for d in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        self.normalizer = normalizer
        self.obs_dim = normalizer.obs_dim
        self.action_dim = action_dim
        layers = []
        input_dim = self.obs_dim
        for output_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, output_dim), nn.ELU()])
            input_dim = output_dim
        layers.append(nn.Linear(input_dim, action_dim))
        self.actor = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.normalizer(obs))

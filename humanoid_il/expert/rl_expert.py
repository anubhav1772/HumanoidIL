from pathlib import Path

import torch

"""The expert wrapper is responsible for loading the pretrained policy, 
    performing inference and validating input/output dimensions."""

class RLExpert:

    def __init__(self, checkpoint, device, obs_dim=1060, action_dim=29):
        self.model = torch.jit.load(str(Path(checkpoint)), map_location=device).eval()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

    @torch.inference_mode()
    def __call__(self, obs):
        if obs.ndim != 2 or obs.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected [N, {self.obs_dim}], got {tuple(obs.shape)}")
        if not torch.isfinite(obs).all():
            raise ValueError("Non-finite actor observations")
        action = self.model(obs)
        if action.shape != (obs.shape[0], self.action_dim):
            raise ValueError(f"Unexpected action shape {tuple(action.shape)}")
        if not torch.isfinite(action).all():
            raise ValueError("Non-finite expert actions")
        return action

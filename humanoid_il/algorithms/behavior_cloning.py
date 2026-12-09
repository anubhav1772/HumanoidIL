"""Supervised policy optimization and sample-weighted imitation metrics."""
import math

import torch
from torch import nn


class ImitationMetrics:
    """Accumulate per-joint errors; the final partial batch has its true weight."""
    def __init__(self, action_dim, device, mean_action):
        self.count = 0
        self.sse = torch.zeros(action_dim, dtype=torch.float64, device=device)
        self.sae = torch.zeros_like(self.sse)
        self.zero_sse = torch.zeros_like(self.sse)
        self.mean_sse = torch.zeros_like(self.sse)
        self.max_error = torch.zeros_like(self.sse)
        self.mean_action = mean_action.to(device)

    @torch.no_grad()
    def update(self, prediction, target):
        if prediction.shape != target.shape or target.ndim != 2 or target.size(1) != self.sse.numel():
            raise ValueError('Expected equally shaped [batch, action_dim] tensors')
        error = (prediction.detach() - target).abs()
        self.count += target.size(0)
        self.sse += error.square().sum(dim=0, dtype=torch.float64)
        self.sae += error.sum(dim=0, dtype=torch.float64)
        self.zero_sse += target.square().sum(dim=0, dtype=torch.float64)
        self.mean_sse += (target - self.mean_action).square().sum(dim=0, dtype=torch.float64)
        self.max_error = torch.maximum(self.max_error, error.amax(dim=0))

    def result(self):
        if not self.count:
            raise ValueError('Empty metric accumulator')
        mse = self.sse / self.count
        mae = self.sae / self.count
        zero = self.zero_sse / self.count
        baseline = self.mean_sse / self.count
        global_mse, global_baseline = mse.mean().item(), baseline.mean().item()
        if not all(torch.isfinite(x).all().item() for x in (mse, mae, zero, baseline, self.max_error)):
            raise FloatingPointError('Nonfinite imitation metrics')
        return dict(samples=self.count, mse=global_mse, rmse=math.sqrt(global_mse), mae=mae.mean().item(),
                    max_abs_error=self.max_error.max().item(), zero_mse=zero.mean().item(), mean_mse=global_baseline,
                    skill_vs_mean=1-global_mse/global_baseline if global_baseline > 0 else None,
                    joint_mse=mse.tolist(), joint_rmse=mse.sqrt().tolist(), joint_mae=mae.tolist(),
                    joint_max_abs_error=self.max_error.tolist(), joint_zero_mse=zero.tolist(), joint_mean_mse=baseline.tolist())


class BehaviorCloning:
    """One optimizer step on raw observations and raw expert action labels."""
    def __init__(self, model, learning_rate=3e-4, weight_decay=1e-5, max_grad_norm=1.0):
        if not all(math.isfinite(v) for v in (learning_rate, weight_decay, max_grad_norm)) or learning_rate <= 0 or weight_decay < 0 or max_grad_norm <= 0:
            raise ValueError('Invalid optimizer configuration')
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.max_grad_norm = max_grad_norm

    def update(self, obs, target):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(obs)
        if prediction.shape != target.shape:
            raise ValueError('Prediction and target shapes differ')
        loss = nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite BC loss')
        loss.backward()
        # Returns the total norm BEFORE clipping; raises if gradients are nonfinite.
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        return prediction.detach(), loss.detach(), grad_norm.detach()


@torch.inference_mode()
def evaluate(model, loader, device, mean_action):
    model.eval()
    metrics = ImitationMetrics(model.action_dim, device, mean_action)
    for obs, target in loader:
        obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)
        metrics.update(model(obs), target)
    return metrics.result()

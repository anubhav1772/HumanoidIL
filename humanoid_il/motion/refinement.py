"""Opt-in M3.3.1 refinement: GPU reset weights, projected log-std and rollout diagnostics."""
import math

import torch

from humanoid_il.motion.multi_tracking_training import StatsEnv


class AdaptiveMotionSampler:
    """Estimate completed-episode lengths, then compensate for short episode occupancy.

    Update once per PPO rollout, not per reset. All tensors stay on the library device.
    Unobserved motions retain their EMA; the uniform mixture preserves coverage.
    """
    def __init__(self, library, seed=42, alpha=.05, beta=.5, exponent=1., min_duration=25):
        self.library = library
        self.n, self.horizon, self.device = library.num_motions, library.episode_steps, library.device
        if not (0 < alpha <= 1 and 0 <= beta <= 1 and math.isfinite(exponent) and exponent >= 0 and 1 <= min_duration <= self.horizon):
            raise ValueError('Invalid adaptive sampling parameters')
        self.alpha, self.beta, self.exponent, self.min_duration = alpha, beta, exponent, min_duration
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.duration = torch.full((self.n,), float(self.horizon), device=self.device)
        self.probabilities = torch.full_like(self.duration, 1. / self.n)
        self.episode_count = torch.zeros_like(self.duration)
        self.length_sum = torch.zeros_like(self.duration)
        self.total_episodes = torch.zeros_like(self.duration)

    def sample(self, count):
        ids = torch.multinomial(self.probabilities, count, replacement=True, generator=self.generator)
        return ids, self.library._sample_starts(ids, self.generator)

    def observe(self, ids, lengths, done):
        """Pre-reset motion IDs/lengths; unfinished episodes never update estimates."""
        done = done.reshape(-1).bool()
        lengths = lengths.float()
        self.episode_count.scatter_add_(0, ids, done.float())
        self.length_sum.scatter_add_(0, ids, torch.where(done, lengths, 0.))

    def update(self):
        seen = self.episode_count > 0
        mean = self.length_sum / self.episode_count.clamp_min(1)
        self.duration.copy_(torch.where(seen, (1-self.alpha)*self.duration + self.alpha*mean, self.duration))
        w = (self.horizon / self.duration.clamp_min(self.min_duration)).pow(self.exponent)
        self.probabilities.copy_((1-self.beta)/self.n + self.beta*w/w.sum())
        self.total_episodes.add_(self.episode_count)
        self.episode_count.zero_()
        self.length_sum.zero_()

    def report(self):
        rows = zip(self.library.clips, self.probabilities.cpu().tolist(), self.duration.cpu().tolist(), self.total_episodes.cpu().tolist())
        result = {}
        for clip, probability, duration, episodes in rows:
            key = f"Sampling/{clip['name']}"
            result.update({f'{key}/probability': probability, f'{key}/episode_length_ema': duration, f'{key}/episodes_observed': int(episodes)})
        return result


def configure_exploration(runner, initial_std, min_std, max_std):
    """After warm-start: reset only log_std and project after EVERY Adam step.

    The policy remains an unsquashed Gaussian with a tanh mean. No action/log-prob
    transformation is made. The hook is deliberately not serialized in a .pt file.
    """
    if not all(math.isfinite(x) for x in (initial_std, min_std, max_std)) or not 0 < min_std <= initial_std <= max_std:
        raise ValueError('Expected 0 < min_std <= initial_std <= max_std')
    policy = runner.alg.policy
    if getattr(policy, 'noise_std_type', None) != 'log' or not isinstance(policy.log_std, torch.nn.Parameter):
        raise RuntimeError('Refinement requires the vendored log-std Gaussian policy')
    if runner.alg.optimizer.state:
        raise RuntimeError('Exploration reset requires a fresh optimizer, not resume')
    parameter = policy.log_std
    with torch.no_grad():
        previous = parameter.exp().detach().cpu().tolist()
        parameter.fill_(math.log(initial_std))
    handle = install_exploration_projection(runner, min_std, max_std)
    return handle, dict(previous_std=previous, initial_std=initial_std, min_std=min_std, max_std=max_std)


def install_exploration_projection(runner, min_std, max_std):
    """Reattach bounds without resetting log_std or Adam moments on resume."""
    if not all(math.isfinite(x) for x in (min_std, max_std)) or not 0 < min_std <= max_std:
        raise ValueError('Invalid exploration bounds')
    policy = runner.alg.policy
    if getattr(policy, 'noise_std_type', None) != 'log' or not isinstance(policy.log_std, torch.nn.Parameter):
        raise RuntimeError('Refinement requires log-std Gaussian policy')
    parameter = policy.log_std
    low, high = math.log(min_std), math.log(max_std)
    if not torch.isfinite(parameter).all() or (parameter < low-1e-6).any() or (parameter > high+1e-6).any():
        raise ValueError('Restored log-std outside configured bounds')
    def project(_optimizer, _args, _kwargs):
        with torch.no_grad():
            parameter.clamp_(low, high)
    return runner.alg.optimizer.register_step_post_hook(project)


class RefinementStatsEnv(StatsEnv):
    """Collect PPO-only diagnostics after video robot slicing, using pre-reset extras."""
    def __init__(self, env, sampler=None):
        super().__init__(env)
        self.sampler = sampler
        self.policy = None
        self.duration_count = torch.zeros(self.library.num_motions, device=self.device)
        self.duration_sum = torch.zeros_like(self.duration_count)
        self.counts = torch.zeros(6, device=self.device, dtype=torch.float64)
        self.elements = 0
        self.transitions = 0
        self.smoothness_stats = None

    def step(self, actions):
        if self.policy is None:
            raise RuntimeError('Attach PPO policy before collecting diagnostics')
        with torch.no_grad():
            # RSL-RL act() populated this distribution for exactly this batch.
            mean = self.policy.action_mean
            if mean.shape != actions.shape:
                raise RuntimeError('Policy distribution/action shape mismatch')
            self.counts[0].add_((actions.abs() > 1.).sum())
            self.counts[1].add_((mean.abs() >= .99).sum())
            self.elements += actions.numel()
        obs, rewards, done, extras = super().step(actions)
        with torch.no_grad():
            if 'smoothness' in extras:
                from humanoid_il.motion.smoothness import SmoothnessStats
                if self.smoothness_stats is None:
                    self.smoothness_stats = SmoothnessStats(self.library)
                self.smoothness_stats.add(extras)
            ids = extras['motion_ids']
            lengths = extras['frame_ids'] - extras['start_frames']
            terminal = done.reshape(-1).bool()
            self.duration_count.scatter_add_(0, ids, terminal.float())
            self.duration_sum.scatter_add_(0, ids, torch.where(terminal, lengths.float(), 0.))
            if self.sampler is not None:
                self.sampler.observe(ids, lengths, terminal)
            metrics = extras['metrics']
            self.counts[2].add_(metrics['failed'].sum())
            for i, key in enumerate(('root_height', 'root_position', 'root_orientation'), 3):
                self.counts[i].add_(metrics[f'termination_{key}'].sum())
            self.transitions += actions.shape[0]
        return obs, rewards, done, extras

    def evaluate(self):
        result = super().evaluate()
        if self.smoothness_stats is not None:
            result.update(self.smoothness_stats.log_report())
            self.smoothness_stats.clear()
        if self.sampler is not None:
            self.sampler.update()
            result.update(self.sampler.report())
        counts = self.counts.cpu().tolist()
        lengths = self.duration_sum.cpu().tolist()
        episodes = self.duration_count.cpu().tolist()
        for i, clip in enumerate(self.library.clips):
            name = clip['name']
            key = f'Sampling/{name}'
            result[f'{key}/transition_fraction'] = result[f'Motion/{name}/transitions'] / max(self.transitions, 1)
            if self.sampler is None:
                result[f'{key}/probability'] = 1. / self.library.num_motions
            if episodes[i]:
                result[f'{key}/mean_terminal_length'] = lengths[i]/episodes[i]
        if self.elements:
            result.update({'Policy/action_clip_fraction': counts[0]/self.elements,
                           'Policy/deterministic_saturation_fraction': counts[1]/self.elements})
        if self.policy is not None:
            std = self.policy.log_std.detach().exp()
            result.update({'Policy/std_min': std.min().item(), 'Policy/std_max': std.max().item(), 'Policy/std_mean': std.mean().item()})
        result['Termination/failures'] = int(counts[2])
        for i, key in enumerate(('root_height', 'root_position', 'root_orientation'), 3):
            result[f'Termination/{key}'] = int(counts[i])
            if counts[2]:
                result[f'Termination/{key}_fraction_of_failures'] = counts[i]/counts[2]
        self.counts.zero_()
        self.duration_count.zero_()
        self.duration_sum.zero_()
        self.elements = self.transitions = 0
        return result

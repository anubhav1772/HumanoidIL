"""Streaming statistics for the G1 locomotion demonstration schema."""
import json
from pathlib import Path

import numpy as np

from humanoid_il.dataset.diagnostics import ActionAudit, diagnose_split


class RunningMoments:
    """Population moments using parallel Welford updates in float64."""

    def __init__(self, dim):
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.minimum = np.full(dim, np.inf)
        self.maximum = np.full(dim, -np.inf)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not len(x):
            return
        if not np.isfinite(x).all():
            raise ValueError('Non-finite input to moments')
        k = len(x)
        mean = x.mean(axis=0)
        delta = mean - self.mean
        centered = x - mean
        self.m2 += np.einsum('ij,ij->j', centered, centered) + delta**2 * self.n * k / (self.n + k)
        self.mean += delta * k / (self.n + k)
        self.n += k
        self.minimum = np.minimum(self.minimum, x.min(axis=0))
        self.maximum = np.maximum(self.maximum, x.max(axis=0))

    def result(self):
        if not self.n:
            return None
        variance = np.maximum(self.m2 / self.n, 0)
        return dict(count=self.n, mean=self.mean.tolist(), variance=variance.tolist(), std=np.sqrt(variance).tolist(), min=self.minimum.tolist(), max=self.maximum.tolist())


def frame_names(meta):
    if meta['task'] != 'g1_loco' or meta['obs_dim'] != 106 * meta['history_length'] or meta['action_dim'] != 29:
        raise ValueError('Only the verified g1_loco 106-feature frame schema is supported')
    joints = meta['observation_joint_names']
    actions = meta['action_joint_names']
    if len(joints) != 29 or len(actions) != 29 or len(set(joints)) != 29 or set(joints) != set(actions):
        raise ValueError('Invalid joint mappings')
    return ([f'base_angular_velocity/{a}' for a in 'xyz'] + [f'projected_gravity/{a}' for a in 'xyz']
            + ['command/vx', 'command/vy', 'command/yaw_rate']
            + [f'wb_command/{name}' for name in ('left_x', 'left_y', 'left_z', 'right_x', 'right_y', 'right_z', 'roll', 'pitch', 'yaw', 'height')]
            + [f'joint_position/{j}' for j in joints] + [f'joint_velocity/{j}' for j in joints]
            + [f'previous_action/{j}' for j in actions])


def describe_sample(x):
    """Approximate percentiles and standardized moments from uniform sampled rows."""
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99], axis=0)
    centered = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    std = np.sqrt(np.mean(centered**2, axis=0))
    z = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
    return dict(percentiles={str(p): row.tolist() for p, row in zip([1, 5, 25, 50, 75, 95, 99], q)}, skewness=np.mean(z**3, axis=0).tolist(), excess_kurtosis=(np.mean(z**4, axis=0) - 3).tolist(), constant_sample=(std == 0).tolist())


def correlation(x):
    x = x.astype(np.float64)
    x -= x.mean(axis=0)
    norm = np.sqrt(np.einsum('ij,ij->j', x, x))
    x = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)
    return np.clip(x.T @ x, -1, 1)


def temporal_profile(actions, ids, dt):
    """Sampled complete/partial episode segments; never cross resets."""
    lags = np.array([1, 2, 5, 10, 25, 50, 100])
    num = np.zeros((len(lags), actions.shape[-1]))
    den = np.zeros_like(num)
    nfft = 256
    psd = np.zeros((nfft // 2 + 1, actions.shape[-1]))
    windows = 0
    taper = np.hanning(nfft)[:, None]
    for e in range(actions.shape[1]):
        boundaries = np.r_[0, np.flatnonzero(np.diff(ids[:, e])) + 1, len(ids)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            x = actions[start:end, e].astype(np.float64)
            x -= x.mean(axis=0)
            for i, lag in enumerate(lags):
                if len(x) <= lag:
                    continue
                left, right = x[:-lag], x[lag:]
                num[i] += np.sum(left * right, axis=0)
                den[i] += np.sqrt(np.sum(left**2, axis=0) * np.sum(right**2, axis=0))
            for offset in range(0, len(x) - nfft + 1, nfft // 2):
                segment = x[offset:offset+nfft]
                fft = np.fft.rfft((segment - segment.mean(axis=0)) * taper, axis=0)
                power = np.abs(fft)**2 * dt / np.sum(taper**2)
                power[1:-1] *= 2
                psd += power
                windows += 1
    acf = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return dict(lags_s=(lags * dt).tolist(), autocorrelation=acf.tolist(), valid_autocorrelation=(den > 0).tolist(), frequency_hz=np.fft.rfftfreq(nfft, dt).tolist(), psd=(psd / max(windows, 1)).tolist(), windows=windows)


def analyze_split(path, sample_size=30000, temporal_envs=16, seed=42, action_limit=100.0):
    path = Path(path)
    meta = json.loads((path / 'metadata.json').read_text())
    names = frame_names(meta)
    n, d, a = meta['num_envs'], meta['obs_dim'], meta['action_dim']
    audit = ActionAudit(a, action_limit)
    total_expected = meta['transitions']
    if meta['status'] != 'complete' or total_expected <= 0:
        raise ValueError(f'{path}: incomplete dataset')
    rng = np.random.default_rng(seed)
    # Draw globally uniform rows without replacement; locate them in each shard.
    selected = np.sort(rng.choice(total_expected, min(sample_size, total_expected), replace=False))
    envs = np.sort(rng.choice(n, min(temporal_envs, n), replace=False))
    obs_stats, action_stats, reward_stats = RunningMoments(d), RunningMoments(a), RunningMoments(1)
    delta_stats, delta2_stats = RunningMoments(a), RunningMoments(a)
    samples, time_actions, time_ids, episodes = [], [], [], []
    running_return = np.zeros(n, dtype=np.float64)
    expected_id, expected_step = np.arange(n), np.zeros(n, dtype=np.int64)
    prev_action = prev_delta = prev_id = prev2_id = None
    total = 0
    files = sorted(path.glob('shard_*.npz'))
    if len(files) != meta['shards'] or not files:
        raise ValueError(f'{path}: shard count mismatch')
    for i, file in enumerate(files):
        if file.name != f'shard_{i:06d}.npz':
            raise ValueError('Noncontiguous shard numbering')
        with np.load(file, allow_pickle=False) as z:
            obs, act, reward = z['observation'], z['expert_action'], z['reward']
            m = len(obs)
            if not m or m % n or obs.shape != (m, d) or act.shape != (m, a):
                raise ValueError(f'{file}: shape mismatch')
            if not np.array_equal(act, z['executed_action']) or not z['teacher_control'].all():
                raise ValueError(f'{file}: expected expert-only dataset')
            ids, steps, done, timeout, env_id = (z[k].reshape(-1, n) for k in ('episode_id', 'episode_step', 'done', 'timeout', 'env_id'))
            for start in range(0, m, 4096):
                sl = slice(start, start+4096)
                audit.update(act[sl], ids.ravel()[sl], steps.ravel()[sl], env_id.ravel()[sl], reward[sl], done.ravel()[sl], file.name, start)
                obs_stats.update(obs[start:start+4096])
                action_stats.update(act[start:start+4096])
                reward_stats.update(reward[start:start+4096, None])
            lo, hi = np.searchsorted(selected, [total, total+m])
            rows = selected[lo:hi] - total
            samples.append(np.column_stack((obs[rows, -106:], act[rows], reward[rows])))
            act_t, reward_t = act.reshape(-1, n, a), reward.reshape(-1, n)
            time_actions.append(act_t[:, envs].copy())
            time_ids.append(ids[:, envs].copy())
            for t in range(len(ids)):
                if not np.array_equal(env_id[t], np.arange(n)) or not np.array_equal(ids[t], expected_id) or not np.array_equal(steps[t], expected_step) or np.any(timeout[t] & ~done[t]):
                    raise ValueError(f'{file}: episode continuity mismatch')
                current = act_t[t]
                if prev_action is not None:
                    delta = current - prev_action
                    valid = ids[t] == prev_id
                    delta_stats.update(delta[valid])
                    if prev_delta is not None:
                        valid2 = valid & (prev_id == prev2_id)
                        delta2_stats.update((delta - prev_delta)[valid2])
                    prev_delta, prev2_id = delta, prev_id
                prev_action, prev_id = current.copy(), ids[t].copy()
                running_return += reward_t[t]
                for e in np.flatnonzero(done[t]):
                    episodes.append((int(ids[t, e]), int(steps[t, e]+1), float(running_return[e]), bool(timeout[t, e])))
                running_return[done[t]] = 0
                expected_id += n * done[t]
                expected_step = np.where(done[t], 0, expected_step + 1)
            total += m
        print(f'{path.name}: shard {i+1}/{len(files)} ({total:,} rows)', flush=True)
    if total != total_expected or total != meta['completed_steps'] * n:
        raise ValueError('Transition count mismatch')
    if len(episodes) != meta['done_count'] or sum(e[3] for e in episodes) != meta['timeout_count']:
        raise ValueError('Episode count mismatch')
    sample = np.concatenate(samples)
    obs_sample, action_sample = sample[:, :106], sample[:, 106:106+a]
    result = dict(metadata=meta, frame_names=names, observation=obs_stats.result(), action=action_stats.result(), reward=reward_stats.result(), action_difference=delta_stats.result(), action_second_difference=delta2_stats.result(), observation_sample=describe_sample(obs_sample), action_sample=describe_sample(action_sample), sample_rows=len(sample), sample_seed=seed, temporal_env_ids=envs.tolist(), open_episodes=int(np.count_nonzero(expected_step)), episodes=[dict(episode_id=e[0], length=e[1], return_=e[2], timeout=e[3]) for e in episodes], temporal=temporal_profile(np.concatenate(time_actions), np.concatenate(time_ids), meta['policy_dt']), action_correlation=correlation(action_sample).tolist(), joint_position_correlation=correlation(obs_sample[:, 19:48]).tolist())
    result["action_audit"] = audit.result()
    result["diagnostics"] = diagnose_split(result, sample)
    return result, sample

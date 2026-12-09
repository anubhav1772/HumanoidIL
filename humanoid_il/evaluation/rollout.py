"""Accumulate rollout statistics without counting reset boundaries as action changes."""
import csv
import math
from pathlib import Path

import numpy as np


class RolloutMetrics:
    def __init__(self, num_envs, action_dim, dt, action_limit):
        if num_envs < 1 or action_dim < 1 or not math.isfinite(dt) or dt <= 0 or not math.isfinite(action_limit) or action_limit <= 0:
            raise ValueError("Invalid rollout dimensions or limits")
        self.n, self.action_dim, self.dt, self.limit = num_envs, action_dim, dt, action_limit
        self.length = np.zeros(num_envs, dtype=np.int64)
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.previous = np.zeros((num_envs, action_dim), dtype=np.float64)
        self.valid_previous = np.zeros(num_envs, dtype=bool)
        self.episodes, self.rows = [], []
        self.reward_sum = self.xy_sse = self.yaw_sse = self.delta_sse = 0.0
        self.delta_count = self.exceedances = 0
        self.max_action = 0.0

    def update(self, actions, rewards, done, timeout, command, velocity):
        """Command and velocity are sampled together BEFORE the action; rewards/dones AFTER it."""
        a = np.asarray(actions, dtype=np.float64)
        r = np.asarray(rewards, dtype=np.float64)
        d, t = np.asarray(done, dtype=bool), np.asarray(timeout, dtype=bool)
        c, v = np.asarray(command, dtype=np.float64), np.asarray(velocity, dtype=np.float64)
        if a.shape != (self.n, self.action_dim) or any(x.shape != (self.n,) for x in (r, d, t)) or c.shape != (self.n, 3) or v.shape != c.shape:
            raise ValueError("Unexpected rollout tensor shape")
        if not all(np.isfinite(x).all() for x in (a, r, c, v)) or np.any(t & ~d):
            raise ValueError("Nonfinite rollout value or inconsistent timeout flag")
        err = v - c
        xy = float(np.square(err[:, :2]).sum())
        yaw = float(np.square(err[:, 2]).sum())
        self.xy_sse += xy
        self.yaw_sse += yaw
        self.reward_sum += float(r.sum())
        magnitude = np.abs(a).max(axis=1)
        exceed = int((magnitude > self.limit).sum())
        self.exceedances += exceed
        self.max_action = max(self.max_action, float(magnitude.max()))
        delta = a[self.valid_previous] - self.previous[self.valid_previous]
        self.delta_sse += float(np.square(delta).sum())
        self.delta_count += delta.size
        self.previous[:] = a
        self.valid_previous[:] = ~d
        self.length += 1
        self.returns += r
        step = len(self.rows) + 1
        for i in np.flatnonzero(d):
            self.episodes.append(dict(env_id=int(i), end_step=step, length=int(self.length[i]), return_=float(self.returns[i]), timeout=bool(t[i])))
        self.length[d] = 0
        self.returns[d] = 0
        self.rows.append(dict(step=step, time_s=step*self.dt, reward_mean=float(r.mean()), done=int(d.sum()), timeout=int(t.sum()),
                              premature=int((d & ~t).sum()), command_vx=float(c[:, 0].mean()), command_vy=float(c[:, 1].mean()), command_yaw=float(c[:, 2].mean()),
                              actual_vx=float(v[:, 0].mean()), actual_vy=float(v[:, 1].mean()), actual_yaw=float(v[:, 2].mean()),
                              planar_velocity_rmse=math.sqrt(xy/self.n), yaw_rate_rmse=math.sqrt(yaw/self.n), max_raw_action=float(magnitude.max()), action_limit_exceedances=exceed))

    def summary(self):
        n = self.n * len(self.rows)
        completed = len(self.episodes)
        timeouts = sum(e['timeout'] for e in self.episodes)
        returns = [e['return_'] for e in self.episodes]
        lengths = [e['length'] for e in self.episodes]
        return dict(steps=len(self.rows), transitions=n, simulated_seconds_per_env=len(self.rows)*self.dt,
                    completed_episodes=completed, timeout_count=timeouts, premature_count=completed-timeouts,
                    timeout_fraction_completed=timeouts/completed if completed else None,
                    partial_episodes=int((self.length > 0).sum()), partial_episode_steps=int(self.length.sum()),
                    mean_completed_return=float(np.mean(returns)) if completed else None,
                    mean_completed_length=float(np.mean(lengths)) if completed else None,
                    mean_step_reward=self.reward_sum/n if n else None,
                    planar_velocity_rmse=math.sqrt(self.xy_sse/n) if n else None,
                    yaw_rate_rmse=math.sqrt(self.yaw_sse/n) if n else None,
                    max_raw_action=self.max_action if n else None, action_limit_exceedances=self.exceedances,
                    raw_action_delta_rms=math.sqrt(self.delta_sse/self.delta_count) if self.delta_count else None)

    def save_csv(self, directory):
        directory = Path(directory)
        for name, rows, fields in [('steps.csv', self.rows, list(self.rows[0]) if self.rows else ['step']),
                                   ('episodes.csv', self.episodes, ['env_id', 'end_step', 'length', 'return_', 'timeout'])]:
            with (directory/name).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

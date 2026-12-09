"""Expert supervision diagnostics on student-controlled observations (no training)."""
import csv
import json
from pathlib import Path

import numpy as np


class ExpertDisagreement:
    def __init__(self, joint_names, policy_dt, pre_failure_seconds=1.0):
        self.joint_names = list(joint_names)
        self.dt = float(policy_dt)
        if not self.joint_names or self.dt <= 0 or pre_failure_seconds <= 0:
            raise ValueError('Invalid diagnostic configuration')
        self.window = max(1, round(pre_failure_seconds / self.dt))
        self.rows, self.dones, self.timeouts = [], [], []
        self.joint_sse = np.zeros(len(self.joint_names), dtype=np.float64)
        self.expert_max = self.student_max = 0.0

    def update(self, student, expert, done, timeout):
        student, expert = np.asarray(student), np.asarray(expert)
        if student.ndim != 2 or student.shape != expert.shape or student.shape[1] != len(self.joint_names):
            raise ValueError('Expert/student action shape mismatch')
        if not student.size or not np.isfinite(student).all() or not np.isfinite(expert).all():
            raise ValueError('Nonfinite or empty action array')
        done, timeout = np.asarray(done, dtype=bool).reshape(-1), np.asarray(timeout, dtype=bool).reshape(-1)
        if done.size != student.shape[0] or timeout.shape != done.shape:
            raise ValueError('Termination mask shape mismatch')
        if self.rows and done.shape != self.rows[0].shape:
            raise ValueError('Environment count changed during rollout')
        squared = np.square(student.astype(np.float64) - expert.astype(np.float64))
        self.rows.append(squared.mean(axis=1))
        self.dones.append(done.copy())
        self.timeouts.append(timeout.copy())
        self.joint_sse += squared.sum(axis=0)
        self.expert_max = max(self.expert_max, float(np.abs(expert).max()))
        self.student_max = max(self.student_max, float(np.abs(student).max()))

    def save(self, output):
        output = Path(output)
        if not self.rows:
            return
        mse, done, timeout = map(np.stack, (self.rows, self.dones, self.timeouts))
        failures = done & ~timeout
        # Last second before each premature termination, including the action
        # causing the terminal transition. Never cross a previous episode reset.
        pre_failure = np.zeros_like(done)
        for step, env in np.argwhere(failures):
            start = max(0, step - self.window + 1)
            previous = np.flatnonzero(done[start:step, env])
            if previous.size:
                start += int(previous[-1]) + 1
            pre_failure[start:step + 1, env] = True
        other = ~pre_failure
        joint_rmse = np.sqrt(self.joint_sse / mse.size)
        report = {
            'transitions': int(mse.size), 'steps': len(mse), 'num_envs': mse.shape[1],
            'online_mse': float(mse.mean()), 'online_rmse': float(np.sqrt(mse.mean())),
            'per_transition_mse_percentiles': {f'p{p}': float(np.percentile(mse, p)) for p in (50, 95, 99, 99.9)},
            'max_transition_mse': float(mse.max()),
            'premature_count': int(failures.sum()), 'timeout_count': int((done & timeout).sum()),
            'pre_failure_window_steps': self.window,
            'pre_failure_samples': int(pre_failure.sum()),
            'pre_failure_mse': float(mse[pre_failure].mean()) if pre_failure.any() else None,
            'other_mse': float(mse[other].mean()) if other.any() else None,
            'expert_max_raw_action': self.expert_max, 'student_max_raw_action': self.student_max,
        }
        (output / 'disagreement.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        np.savez_compressed(output / 'disagreement.npz', mse=mse, done=done, timeout=timeout, pre_failure=pre_failure, policy_dt=self.dt)
        with (output / 'disagreement_joints.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['joint', 'rmse'])
            writer.writerows(zip(self.joint_names, joint_rmse))
        return report

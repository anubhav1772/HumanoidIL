"""Verify the runtime ABI against the saved training data contract."""
import math


def check_contract(expected, actual):
    for key in ('task', 'obs_dim', 'action_dim', 'history_length', 'observation_joint_names', 'action_joint_names'):
        if expected[key] != actual[key]:
            raise ValueError(f'Runtime contract mismatch: {key}: expected {expected[key]!r}, got {actual[key]!r}')
    for key in ('policy_dt', 'action_scale'):
        if not math.isclose(float(expected[key]), float(actual[key]), rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f'Runtime contract mismatch: {key}: expected {expected[key]}, got {actual[key]}')

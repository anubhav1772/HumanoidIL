"""Simulator-independent checks for kinematic reference playback."""
import numpy as np


def quaternion_order(identity):
    """Infer layout only from an approximately identity unit quaternion.

    Allow up to 1e-3 rad of initialization drift; q and -q are equivalent.
    A substantially rotated root is ambiguous and must not be guessed.
    """
    q = np.asarray(identity, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError('Expected a finite initial root quaternion')
    norm = np.linalg.norm(q)
    if not np.isclose(norm, 1.0, rtol=0.0, atol=1e-3):
        raise ValueError(f'Expected a unit initial root quaternion: {q}')
    q = q / norm
    max_vector_norm = np.sin(0.5e-3)
    if np.linalg.norm(q[1:]) <= max_vector_norm:
        return 'wxyz'
    if np.linalg.norm(q[:3]) <= max_vector_norm:
        return 'xyzw'
    raise ValueError(f'Cannot infer quaternion order from non-identity root: {q}')


def to_wxyz(q, order):
    if order not in ('wxyz', 'xyzw'):
        raise ValueError('Unknown quaternion order')
    return q if order == 'wxyz' else q[..., [3, 0, 1, 2]]


def from_wxyz(q, order):
    if order not in ('wxyz', 'xyzw'):
        raise ValueError('Unknown quaternion order')
    return q if order == 'wxyz' else q[..., [1, 2, 3, 0]]


def rotation_error(q, target):
    q, target = np.asarray(q, dtype=float), np.asarray(target, dtype=float)
    if not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite root quaternion')
    a, b = np.linalg.norm(q), np.linalg.norm(target)
    if not np.isclose(a, 1, atol=1e-3) or not np.isclose(b, 1, atol=1e-3):
        raise ValueError('Expected unit quaternions')
    return float(2*np.arccos(np.clip(abs(np.dot(q, target)/(a*b)), 0, 1)))


def match_bodies(source_names, target_names):
    source, target = list(source_names), list(target_names)
    if len(set(source)) != len(source) or len(set(target)) != len(target):
        raise ValueError('Duplicate body names')
    common = [name for name in target if name in source]
    required = {'pelvis', 'torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link',
                'left_wrist_roll_link', 'right_wrist_roll_link'}
    if not required.issubset(common):
        raise ValueError(f'Missing required matching bodies: {sorted(required-set(common))}')
    return common, [source.index(n) for n in common], [target.index(n) for n in common]


def fk_summary(actual, reference, names):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape or actual.ndim != 3 or actual.shape[1:] != (len(names), 3) or len(actual) == 0:
        raise ValueError('Expected equally shaped [T,B,3] body positions')
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError('Nonfinite FK data')
    err = np.linalg.norm(actual-reference, axis=-1)
    return dict(rmse_m=float(np.sqrt(np.mean(err**2))), max_m=float(err.max()),
                per_body_rmse_m=dict(zip(names, np.sqrt(np.mean(err**2, axis=0)).tolist())),
                per_body_max_m=dict(zip(names, err.max(axis=0).tolist())))

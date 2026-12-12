"""Versioned, pickle-free G1 kinematic reference trajectories (SI, Z-up)."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FORMAT = 'humanoidil_g1_motion_v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def continuous_quat(q):
    q = np.asarray(q, dtype=np.float64).copy()
    if q.ndim != 2 or q.shape[1] != 4 or not np.isfinite(q).all():
        raise ValueError('Expected finite [T,4] wxyz quaternions')
    norms = np.linalg.norm(q, axis=1)
    if not np.allclose(norms, 1, atol=1e-3):
        raise ValueError('Expected unit quaternions')
    q /= norms[:, None]
    for i in range(1, len(q)):
        if np.dot(q[i-1], q[i]) < 0:
            q[i] *= -1
    return q


def reorder(values, source_names, target_names):
    source_names, target_names = list(source_names), list(target_names)
    values = np.asarray(values)
    if (values.ndim != 2 or values.shape[1] != len(source_names) or len(set(source_names)) != len(source_names)
            or len(set(target_names)) != len(target_names) or set(source_names) != set(target_names)):
        raise ValueError('Joint names must be unique and match exactly')
    return values[:, [source_names.index(name) for name in target_names]]


def resample(root_pos, root_quat, joint_pos, source_fps, target_fps=50):
    """Linear translation/hinge interpolation; quaternion SLERP; never extrapolate."""
    if not all(math.isfinite(f) and f > 0 for f in (source_fps, target_fps)):
        raise ValueError('Invalid frame rate')
    p, q, j = np.asarray(root_pos, dtype=np.float64), continuous_quat(root_quat), np.asarray(joint_pos, dtype=np.float64)
    n = len(q)
    if n < 2 or p.shape != (n, 3) or j.shape != (n, 29) or not np.isfinite(p).all() or not np.isfinite(j).all():
        raise ValueError('Expected >=2 finite G1 frames')
    t = np.arange(n, dtype=np.float64)/source_fps
    count = int(np.floor(t[-1]*target_fps + 1e-9))+1
    if count < 2:
        raise ValueError('Clip too short for requested sampling rate')
    target_t = np.arange(count, dtype=np.float64)/target_fps
    # Tolerance handles floating point error at the final endpoint only.
    target_t = np.minimum(target_t, t[-1])
    def linear(x):
        return np.stack([np.interp(target_t, t, x[:, i]) for i in range(x.shape[1])], axis=1)
    rot = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(target_t)
    return linear(p), continuous_quat(rot.as_quat()[:, [3, 0, 1, 2]]), linear(j)


def velocities(root_pos, root_quat, joint_pos, fps):
    """Central differences for translation and hinges; SO(3) differences in world frame."""
    dt = 1/fps
    rot = Rotation.from_quat(root_quat[:, [1, 2, 3, 0]])
    omega = np.empty_like(root_pos)
    omega[0] = (rot[1]*rot[0].inv()).as_rotvec()/dt
    omega[-1] = (rot[-1]*rot[-2].inv()).as_rotvec()/dt
    if len(rot) > 2:
        omega[1:-1] = (rot[2:]*rot[:-2].inv()).as_rotvec()/(2*dt)
    return np.gradient(root_pos, dt, axis=0), omega, np.gradient(joint_pos, dt, axis=0)


def make_reference(root_pos, root_quat, joint_pos, names, source_fps, target_fps=50):
    names = list(names)
    if len(names) != 29 or len(set(names)) != 29 or not all(isinstance(n, str) and n for n in names):
        raise ValueError('Expected 29 unique G1 joint names')
    p, q, j = resample(root_pos, root_quat, joint_pos, source_fps, target_fps)
    v, w, dq = velocities(p, q, j, target_fps)
    result = dict(format=np.asarray(FORMAT), fps=np.asarray(target_fps, dtype=np.float64), joint_names=np.asarray(names),
                  root_pos_w=p, root_quat_wxyz=q, joint_pos=j, root_lin_vel_w=v, root_ang_vel_w=w, joint_vel=dq)
    return {k: x.astype(np.float32) if x.ndim > 0 and x.dtype.kind == 'f' else x for k, x in result.items()}


def validate_reference(data, expected_names=None):
    if data['format'].item() != FORMAT or data['fps'].shape != () or not np.isfinite(data['fps']) or data['fps'] <= 0:
        raise ValueError('Invalid reference format or fps')
    names = data['joint_names']
    if names.shape != (29,) or names.dtype.kind != 'U' or len(set(names.tolist())) != 29:
        raise ValueError('Invalid joint names')
    if expected_names is not None and names.tolist() != list(expected_names):
        raise ValueError('Reference joint ordering mismatch')
    n = len(data['root_pos_w'])
    if n < 2:
        raise ValueError('Reference must contain at least two frames')
    for key, width in [('root_pos_w', 3), ('root_quat_wxyz', 4), ('joint_pos', 29), ('root_lin_vel_w', 3), ('root_ang_vel_w', 3), ('joint_vel', 29)]:
        x = data[key]
        if x.shape != (n, width) or x.dtype.kind != 'f' or not np.isfinite(x).all():
            raise ValueError(f'Invalid reference field: {key}')
    continuous_quat(data['root_quat_wxyz'])
    if np.any(np.sum(data['root_quat_wxyz'][1:]*data['root_quat_wxyz'][:-1], axis=1) < -1e-6):
        raise ValueError('Discontinuous quaternion signs')
    return n


def load_reference(path, expected_names=None):
    with np.load(path, allow_pickle=False) as data:
        result = {k: data[k] for k in data.files}
    validate_reference(result, expected_names)
    return result


def audit(data, velocity_limits, joint_limits=None):
    n = validate_reference(data)
    fps = float(data['fps'])
    limits = np.asarray(velocity_limits, dtype=float)
    if limits.shape != (29,) or not np.isfinite(limits).all() or (limits <= 0).any():
        raise ValueError('Invalid velocity limits')
    dq = np.abs(data['joint_vel'])
    # Segment speed catches jumps hidden by central differences.
    segment_speed = np.abs(np.diff(data['joint_pos'], axis=0))*fps
    report = dict(frames=n, fps=fps, duration_s=(n-1)/fps,
                  root_height_min_m=float(data['root_pos_w'][:, 2].min()),
                  root_height_max_m=float(data['root_pos_w'][:, 2].max()),
                  max_root_speed_m_s=float(np.linalg.norm(data['root_lin_vel_w'], axis=1).max()),
                  max_joint_speed_rad_s=float(dq.max()), max_segment_joint_speed_rad_s=float(segment_speed.max()),
                  velocity_violation_frames=int((dq > limits).any(axis=1).sum()),
                  velocity_violation_segments=int((segment_speed > limits).any(axis=1).sum()),
                  max_joint_speed_by_name=dict(zip(data['joint_names'].tolist(), segment_speed.max(axis=0).astype(float).tolist())))
    if joint_limits is not None:
        bounds = np.asarray(joint_limits, dtype=float)
        if bounds.shape != (29, 2) or not np.isfinite(bounds).all() or (bounds[:, 0] > bounds[:, 1]).any():
            raise ValueError('Invalid joint limits')
        q = data['joint_pos']
        report['joint_limit_violation_frames'] = int(((q < bounds[:, 0]-1e-5) | (q > bounds[:, 1]+1e-5)).any(axis=1).sum())
    return report

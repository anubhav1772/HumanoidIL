"""Offline operator calibration from MediaPipe pose-only recordings."""
import hashlib
from pathlib import Path

import numpy as np

from .pose import LANDMARK_NAMES

BONES = {
    'shoulder_width': (11, 12), 'hip_width': (23, 24),
    'left_upper_arm': (11, 13), 'right_upper_arm': (12, 14),
    'left_forearm': (13, 15), 'right_forearm': (14, 16),
    'left_thigh': (23, 25), 'right_thigh': (24, 26),
    'left_shin': (25, 27), 'right_shin': (26, 28),
    'left_foot': (29, 31), 'right_foot': (30, 32),
}


def unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError('Degenerate calibration axis')
    return v / length


def neutral_basis(p):
    """Columns are forward, left, up in estimator coordinates."""
    left = unit(p[23] - p[24])
    up_hint = (p[11] + p[12] - p[23] - p[24]) / 2
    forward = unit(np.cross(left, unit(up_hint)))
    up = np.cross(forward, left)
    return np.column_stack((forward, left, up))


def load_recording(path, threshold=0.7):
    if not 0 <= threshold <= 1:
        raise ValueError('Confidence must be in [0, 1]')
    with np.load(path, allow_pickle=False) as data:
        if int(data['schema_version']) != 1 or str(data['backend']) != 'mediapipe':
            raise ValueError(f'{path}: expected MediaPipe schema version 1')
        if tuple(data['landmark_names']) != LANDMARK_NAMES:
            raise ValueError(f'{path}: landmark order mismatch')
        xyz = np.asarray(data['world_xyz'], dtype=np.float64)
        image = np.asarray(data['image_xyz'], dtype=np.float64)
        vis, pres = data['visibility'], data['presence']
        detected, stamps = data['detected'], data['timestamp_ns']
    n = len(xyz)
    if n < 2 or xyz.shape != (n, 33, 3) or image.shape != xyz.shape or vis.shape != (n, 33) or pres.shape != vis.shape or detected.shape != (n,) or stamps.shape != (n,):
        raise ValueError(f'{path}: invalid recording shapes')
    if np.any(np.diff(stamps) <= 0):
        raise ValueError(f'{path}: timestamps must increase')
    in_frame = ((image[:, :, :2] >= 0) & (image[:, :, :2] <= 1)).all(axis=-1)
    valid = (vis >= threshold) & (pres >= threshold) & in_frame & detected[:, None].astype(bool) & np.isfinite(xyz).all(axis=-1)
    return xyz, valid


def summarize(xyz, valid, min_valid=0.9):
    """Robust per-landmark and per-bone estimates; require both hips for centering."""
    if not 0 < min_valid <= 1:
        raise ValueError('Minimum valid fraction must be in (0, 1]')
    valid = valid & valid[:, [23, 24]].all(axis=1)[:, None]
    centered = xyz - xyz[:, [23, 24]].mean(axis=1)[:, None, :]
    p = np.full((33, 3), np.nan)
    rms = {}
    for i in range(11, 33):
        mask = valid[:, i]
        if mask.mean() < min_valid or mask.sum() < 2:
            raise ValueError(f'Insufficient valid samples for {LANDMARK_NAMES[i]}: {mask.mean():.1%}')
        points = centered[mask, i]
        p[i] = np.median(points, axis=0)
        rms[LANDMARK_NAMES[i]] = float(np.sqrt(np.mean(np.sum((points - p[i])**2, axis=1))))
    lengths, cv = {}, {}
    for name, (a, b) in BONES.items():
        mask = valid[:, a] & valid[:, b]
        if mask.mean() < min_valid or mask.sum() < 2:
            raise ValueError(f'Insufficient valid samples for {name}')
        values = np.linalg.norm(centered[mask, a] - centered[mask, b], axis=1)
        if np.median(values) < 1e-8:
            raise ValueError(f'Degenerate bone: {name}')
        lengths[name] = float(np.median(values))
        cv[name] = float(100 * np.std(values) / np.mean(values))
    return p, lengths, cv, rms


def arm_angles(p):
    up = unit((p[11] + p[12] - p[23] - p[24]) / 2)
    return {side: float(np.degrees(np.arccos(np.clip(up @ unit(p[e] - p[s]), -1, 1))))
            for side, s, e in [('left', 11, 13), ('right', 12, 14)]}


def calibrate(standing, tpose, threshold=0.7, min_valid=0.9):
    """Calibrate a fixed neutral frame; keep T-pose as a consistency diagnostic."""
    sx, sv = load_recording(standing, threshold)
    tx, tv = load_recording(tpose, threshold)
    s, sl, scv, srms = summarize(sx, sv, min_valid)
    t, tl, tcv, trms = summarize(tx, tv, min_valid)
    basis = neutral_basis(s)
    angles = {'standing': arm_angles(s), 'tpose': arm_angles(t)}
    change = {k: 100 * (tl[k] / sl[k] - 1) for k in sl}
    warnings = [f'{k}: T-pose length differs from standing by {v:+.1f}%' for k, v in change.items() if abs(v) > 10]
    for side in ('left', 'right'):
        if not 160 <= angles['standing'][side] <= 180:
            warnings.append(f'{side}: standing arm angle outside 160–180 deg')
        if not 80 <= angles['tpose'][side] <= 100:
            warnings.append(f'{side}: T-pose arm angle outside 80–100 deg')
    for tag, cv in [('standing', scv), ('tpose', tcv)]:
        warnings.extend(f'{tag}: {k} length CV {v:.1f}% exceeds 5%' for k, v in cv.items() if v > 5)
    def source(path):
        return {'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    return {
        'schema_version': 1, 'backend': 'mediapipe', 'confidence_threshold': threshold,
        'min_valid_fraction': min_valid, 'sources': {'standing': source(standing), 'tpose': source(tpose)},
        'frame': 'Fixed neutral operator frame: X forward, Y left, Z up; hip-relative; not calibrated world/gravity',
        'basis_in_estimator': basis.tolist(), 'estimator_to_neutral_rotation': basis.T.tolist(),
        'neutral_landmarks_m': {LANDMARK_NAMES[i]: (s[i] @ basis).tolist() for i in range(11, 33)},
        'tpose_landmarks_m': {LANDMARK_NAMES[i]: (t[i] @ basis).tolist() for i in range(11, 33)},
        'bone_length_m': sl, 'tpose_bone_length_m': tl, 'cross_pose_length_change_pct': change,
        'bone_length_cv_pct': {'standing': scv, 'tpose': tcv},
        'landmark_rms_m': {'standing': srms, 'tpose': trms}, 'arm_angles_deg': angles,
        'warnings': warnings, 'global_root_translation_available': False,
    }


def to_neutral(xyz, rotation):
    """Use fixed calibration rotation, not the current pelvis orientation."""
    xyz = np.asarray(xyz, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if xyz.shape[-2:] != (33, 3) or rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError('Invalid landmarks or rotation')
    return (xyz - xyz[..., [23, 24], :].mean(axis=-2, keepdims=True)) @ rotation.T

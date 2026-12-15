"""Calibrated hip-relative reconstruction, with explicit missing-target masks."""
import numpy as np

from .calibration import BONES, to_neutral
from .geometry import body_frame, foot_frame, frame_xy, quat_wxyz, transport, unit
from .pose import LANDMARK_NAMES

CHAINS = {
    'left': (11, 13, 15, 23, 25, 27, 29, 31),
    'right': (12, 14, 16, 24, 26, 28, 30, 32),
}
SEGMENT_NAMES = ('pelvis', 'torso') + tuple(f'{side}_{part}' for side in CHAINS for part in ('upper_arm', 'forearm', 'thigh', 'shin', 'foot'))


class SkeletonReconstructor:
    """Fixed bone lengths and proxy orientations; no global translation or IK."""

    def __init__(self, calibration):
        if calibration.get('schema_version') != 1 or calibration.get('backend') != 'mediapipe':
            raise ValueError('Expected MediaPipe calibration schema 1')
        self.rotation = np.asarray(calibration['estimator_to_neutral_rotation'], dtype=float)
        self.lengths = {k: float(calibration['bone_length_m'][k]) for k in BONES}
        if any(not np.isfinite(v) or v <= 1e-8 for v in self.lengths.values()):
            raise ValueError('Invalid calibrated bone lengths')
        self.neutral = np.full((33, 3), np.nan)
        for i in range(11, 33):
            self.neutral[i] = calibration['neutral_landmarks_m'][LANDMARK_NAMES[i]]
        if not np.isfinite(self.neutral[11:]).all():
            raise ValueError('Nonfinite neutral skeleton')
        to_neutral(self.neutral, self.rotation)  # Validate fixed rotation.
        n = self.neutral
        self.torso_length = np.linalg.norm(n[[11, 12]].mean(axis=0) - n[[23, 24]].mean(axis=0))
        unit(n[[11, 12]].mean(axis=0) - n[[23, 24]].mean(axis=0))
        self.rest_frames, self.foot_offsets = {}, {}
        for side, (s, e, w, h, k, a, heel, toe) in CHAINS.items():
            for part, i, j in [('upper_arm', s, e), ('forearm', e, w), ('thigh', h, k), ('shin', k, a)]:
                direction = unit(n[j] - n[i])
                hint = np.eye(3)[np.argmin(np.abs(direction))]
                self.rest_frames[f'{side}_{part}'] = frame_xy(direction, hint)
            r = foot_frame(n[a], n[heel], n[toe])
            heel_offset = r.T @ (n[heel] - n[a])
            self.foot_offsets[side] = (heel_offset, heel_offset + [self.lengths[f'{side}_foot'], 0, 0])
        self.reset()

    def reset(self):
        self.previous = {}
        self.previous_quat = {}

    def step(self, xyz, valid):
        xyz, valid = np.asarray(xyz, dtype=float), np.asarray(valid, dtype=bool).copy()
        if xyz.shape != (33, 3) or valid.shape != (33,):
            raise ValueError('Expected (33, 3) landmarks and (33,) mask')
        valid &= np.isfinite(xyz).all(axis=1)
        valid &= valid[[23, 24]].all()
        raw = to_neutral(xyz, self.rotation)
        raw[~valid] = np.nan
        p = np.full((33, 3), np.nan)
        origins = np.full((len(SEGMENT_NAMES), 3), np.nan)
        rotations = np.full((len(SEGMENT_NAMES), 4), np.nan)
        active = {}

        def emit(name, origin, r):
            q = quat_wxyz(r)
            if name in self.previous_quat and np.dot(q, self.previous_quat[name]) < 0:
                q = -q
            idx = SEGMENT_NAMES.index(name)
            origins[idx], rotations[idx] = origin, q
            active[name] = r
            self.previous_quat[name] = q

        def pair(a, b, center, length):
            if valid[[a, b]].all() and np.isfinite(center).all():
                try:
                    axis = unit(raw[a] - raw[b])
                except ValueError:
                    return
                p[a], p[b] = center + axis * length / 2, center - axis * length / 2

        pair(23, 24, np.zeros(3), self.lengths['hip_width'])
        if np.isfinite(p[[23, 24]]).all() and valid[[11, 12]].all():
            try:
                up = unit(raw[[11, 12]].mean(axis=0))
                pair(11, 12, up * self.torso_length, self.lengths['shoulder_width'])
                emit('pelvis', np.zeros(3), body_frame(p[23] - p[24], up))
                if np.isfinite(p[[11, 12]]).all():
                    emit('torso', p[[11, 12]].mean(axis=0), body_frame(p[11] - p[12], up))
            except ValueError:
                pass

        for side, (s, e, w, h, k, a, heel, toe) in CHAINS.items():
            for part, i, j in [('upper_arm', s, e), ('forearm', e, w), ('thigh', h, k), ('shin', k, a)]:
                name = f'{side}_{part}'
                if not valid[[i, j]].all() or not np.isfinite(p[i]).all():
                    continue
                try:
                    direction = unit(raw[j] - raw[i])
                    r = transport(self.previous.get(name, self.rest_frames[name]), direction)
                    p[j] = p[i] + self.lengths[name] * direction
                    emit(name, p[i], r)
                except ValueError:
                    continue
            if valid[[a, heel, toe]].all() and np.isfinite(p[a]).all():
                try:
                    r = foot_frame(raw[a], raw[heel], raw[toe])
                    p[heel], p[toe] = [p[a] + r @ offset for offset in self.foot_offsets[side]]
                    emit(f'{side}_foot', p[a], r)
                except ValueError:
                    pass
            # Optional hand landmarks translated with corrected wrist; no finger-length enforcement.
            for i in ([17, 19, 21] if side == 'left' else [18, 20, 22]):
                if valid[[i, w]].all() and np.isfinite(p[w]).all():
                    p[i] = p[w] + raw[i] - raw[w]
        # Do not output stale poses across gaps; reset transported twist for missing segments.
        self.previous = active
        return dict(raw_landmarks_m=raw, raw_valid=valid, corrected_landmarks_m=p,
                    corrected_valid=np.isfinite(p).all(axis=1), segment_pos_m=origins,
                    segment_quat_wxyz=rotations, segment_valid=np.isfinite(rotations).all(axis=1))


def reconstruct(xyz, valid, calibration):
    if len(xyz) == 0 or len(xyz) != len(valid):
        raise ValueError('Empty or misaligned motion')
    solver = SkeletonReconstructor(calibration)
    rows = [solver.step(p, m) for p, m in zip(xyz, valid)]
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def diagnostics(arrays, calibration):
    p, valid = arrays['corrected_landmarks_m'], arrays['corrected_valid']
    raw = arrays['raw_landmarks_m']
    bones = {}
    for name, (a, b) in BONES.items():
        mask = valid[:, a] & valid[:, b]
        target = calibration['bone_length_m'][name]
        if mask.any():
            corrected = np.linalg.norm(p[mask, a] - p[mask, b], axis=1)
            original = np.linalg.norm(raw[mask, a] - raw[mask, b], axis=1)
            bones[name] = {'valid_fraction': float(mask.mean()), 'raw_length_mae_mm': float(1000 * np.mean(abs(original - target))),
                           'corrected_length_max_error_mm': float(1000 * np.max(abs(corrected - target)))}
        else:
            bones[name] = {'valid_fraction': 0., 'raw_length_mae_mm': None, 'corrected_length_max_error_mm': None}
    q, mask = arrays['segment_quat_wxyz'], arrays['segment_valid']
    segments = {}
    for i, name in enumerate(SEGMENT_NAMES):
        adjacent = mask[:-1, i] & mask[1:, i]
        dot = np.sum(q[:-1, i][adjacent] * q[1:, i][adjacent], axis=1)
        angle = np.degrees(2 * np.arccos(np.clip(np.abs(dot), 0, 1)))
        segments[name] = {'valid_fraction': float(mask[:, i].mean()), 'step_angle_p95_deg': float(np.percentile(angle, 95)) if len(angle) else None}
    return {'frames': len(p), 'all_segments_valid_fraction': float(mask.all(axis=1).mean()), 'bones': bones, 'segments': segments,
            'global_root_translation_available': False, 'physics_validated': False}

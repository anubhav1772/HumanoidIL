"""Causal timestamp-aware filtering before fixed-length reconstruction."""
import numpy as np

from .calibration import to_neutral
from .skeleton import CHAINS, SEGMENT_NAMES, SkeletonReconstructor, reconstruct

MISSING, MEASURED, HELD = 0, 1, 2
HIPS = (23, 24)
TORSO = (11, 12, 23, 24)
DEPENDENCIES = {'pelvis': TORSO, 'torso': TORSO}
for side, (s, e, w, h, k, a, heel, toe) in CHAINS.items():
    DEPENDENCIES.update({f'{side}_upper_arm': (*TORSO, e), f'{side}_forearm': (*TORSO, e, w),
                         f'{side}_thigh': (*HIPS, k), f'{side}_shin': (*HIPS, k, a),
                         f'{side}_foot': (*HIPS, k, a, heel, toe)})


class LandmarkFilter:
    """EMA of hip-relative landmarks; hold only until last observation ages out.

    No fabricated observations enter the filter. On a long gap, reacquisition
    resets that landmark. A missing hip invalidates the whole incoming frame.
    """

    def __init__(self, cutoff_hz=3., max_hold_s=.15):
        if not np.isfinite(cutoff_hz) or cutoff_hz <= 0 or not np.isfinite(max_hold_s) or max_hold_s < 0:
            raise ValueError('Expected positive cutoff and nonnegative hold duration')
        self.cutoff_hz, self.max_hold_s = float(cutoff_hz), float(max_hold_s)
        self.reset()

    def reset(self):
        self.last_stamp = None
        self.last_seen = np.full(33, -1, dtype=np.int64)
        self.state = np.full((33, 3), np.nan)

    def step(self, xyz, valid, stamp_ns):
        xyz, valid = np.asarray(xyz, dtype=float), np.asarray(valid, dtype=bool).copy()
        if xyz.shape != (33, 3) or valid.shape != (33,):
            raise ValueError('Expected (33,3) landmarks and (33,) validity mask')
        if not isinstance(stamp_ns, (int, np.integer)) or stamp_ns < 0 or (self.last_stamp is not None and stamp_ns <= self.last_stamp):
            raise ValueError('Timestamps must be nonnegative increasing integer nanoseconds')
        valid &= np.isfinite(xyz).all(axis=1)
        valid &= valid[list(HIPS)].all()
        centered = xyz - xyz[list(HIPS)].mean(axis=0) if valid.any() else np.full_like(xyz, np.nan)
        seen = self.last_seen >= 0
        age = np.full(33, np.inf)
        age[seen] = (stamp_ns - self.last_seen[seen]) * 1e-9
        # Reset when a sample arrives after an expired gap. A zero hold disables
        # missing-target recovery, not filtering of consecutive valid samples.
        consecutive = seen & (self.last_seen == self.last_stamp) if self.last_stamp is not None else np.zeros(33, bool)
        # A large timestamp discontinuity also resets consecutive observations.
        recent = (age <= self.max_hold_s + 1e-12) | (consecutive & (age <= max(.25, self.max_hold_s)))
        smooth = valid & seen & recent
        alpha = -np.expm1(-2 * np.pi * self.cutoff_hz * age[smooth])
        self.state[smooth] += alpha[:, None] * (centered[smooth] - self.state[smooth])
        self.state[valid & ~smooth] = centered[valid & ~smooth]
        self.last_seen[valid] = stamp_ns
        held = ~valid & seen & (age <= self.max_hold_s + 1e-12) & (self.max_hold_s > 0)
        available = valid | held
        self.state[~available] = np.nan
        # Do not resurrect expired states on later frames.
        self.last_seen[~available] = -1
        status = np.zeros(33, np.uint8)
        status[valid], status[held] = MEASURED, HELD
        age[valid] = 0.
        age[~available] = np.nan
        self.last_stamp = int(stamp_ns)
        return self.state.copy(), status, age


class FilteredSkeleton:
    """Stateful causal API suitable for later live integration."""

    def __init__(self, calibration, cutoff_hz=3., max_hold_s=.15):
        self.filter = LandmarkFilter(cutoff_hz, max_hold_s)
        self.skeleton = SkeletonReconstructor(calibration)

    def reset(self):
        self.filter.reset()
        self.skeleton.reset()

    def step(self, xyz, valid, stamp_ns):
        filtered, status, age = self.filter.step(xyz, valid, stamp_ns)
        row = self.skeleton.step(filtered, status != MISSING)
        row['filtered_landmarks_m'] = row['raw_landmarks_m'].copy()
        row['filtered_landmark_status'] = status
        row['filtered_landmark_age_s'] = age
        # Keep raw fields tied to actual measurements, not recovered targets.
        raw_valid = np.asarray(valid, bool).copy() & np.isfinite(xyz).all(axis=1)
        raw_valid &= raw_valid[list(HIPS)].all()
        raw = to_neutral(xyz, self.skeleton.rotation)
        raw[~raw_valid] = np.nan
        row['raw_landmarks_m'], row['raw_valid'] = raw, raw_valid
        segment_status = np.zeros(len(SEGMENT_NAMES), np.uint8)
        segment_age = np.full(len(SEGMENT_NAMES), np.nan)
        for i, name in enumerate(SEGMENT_NAMES):
            if not row['segment_valid'][i]:
                continue
            deps = list(DEPENDENCIES[name])
            if np.any(status[deps] == MISSING):
                raise RuntimeError(f'Unexpected valid segment with missing input: {name}')
            segment_status[i] = HELD if np.any(status[deps] == HELD) else MEASURED
            segment_age[i] = np.max(age[deps])
        row['segment_status'], row['segment_age_s'] = segment_status, segment_age
        return row


def filter_motion(xyz, valid, stamps, calibration, cutoff_hz=3., max_hold_s=.15):
    if len(xyz) < 2 or len(xyz) != len(valid) or len(xyz) != len(stamps):
        raise ValueError('Expected aligned motion with at least two frames')
    engine = FilteredSkeleton(calibration, cutoff_hz, max_hold_s)
    rows = [engine.step(p, m, t) for p, m, t in zip(xyz, valid, stamps)]
    arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    baseline = reconstruct(xyz, valid, calibration)
    arrays.update({f'unfiltered_{k}': v for k, v in baseline.items() if k.startswith(('corrected_', 'segment_'))})
    return arrays


def angular_speed(q, dt, mask):
    dot = np.sum(q[1:][mask] * q[:-1][mask], axis=-1)
    return np.degrees(2 * np.arccos(np.clip(np.abs(dot), 0, 1))) / dt[mask]


def report_motion(arrays, stamps, calibration):
    from .calibration import BONES
    status = arrays['segment_status']
    baseline = arrays['unfiltered_segment_valid']
    dt = np.diff(stamps) * 1e-9
    segments = {}
    for i, name in enumerate(SEGMENT_NAMES):
        measured = status[:, i] == MEASURED
        matched = measured & baseline[:, i]
        pairs = matched[1:] & matched[:-1]
        a = angular_speed(arrays['unfiltered_segment_quat_wxyz'][:, i], dt, pairs)
        b = angular_speed(arrays['segment_quat_wxyz'][:, i], dt, pairs)
        # RMS about each stream's median on matched observed positions. For
        # dynamic motion this is excursion, NOT a measure of pure jitter.
        pos_a = arrays['unfiltered_segment_pos_m'][matched, i]
        pos_b = arrays['segment_pos_m'][matched, i]
        def rms(p):
            return float(1000 * np.sqrt(np.mean(np.sum((p - np.median(p, axis=0))**2, axis=1)))) if len(p) else None
        # Pose differences quantify filter distortion/lag, not absolute error.
        dots = np.sum(arrays['unfiltered_segment_quat_wxyz'][matched, i] * arrays['segment_quat_wxyz'][matched, i], axis=-1)
        # Transported axial twist is path-dependent, so this is proxy rotation difference.
        angles = np.degrees(2 * np.arccos(np.clip(np.abs(dots), 0, 1)))
        segments[name] = dict(baseline_valid_fraction=float(baseline[:, i].mean()), measured_fraction=float(measured.mean()),
                              held_fraction=float((status[:, i] == HELD).mean()), unavailable_fraction=float((status[:, i] == MISSING).mean()),
                              matched_adjacent_pairs=int(pairs.sum()), matched_frames=int(matched.sum()),
                              unfiltered_speed_p95_deg_s=float(np.percentile(a,95)) if len(a) else None,
                              filtered_speed_p95_deg_s=float(np.percentile(b,95)) if len(b) else None,
                              unfiltered_position_rms_mm=rms(pos_a), filtered_position_rms_mm=rms(pos_b),
                              matched_rotation_difference_p95_deg=float(np.percentile(angles,95)) if len(angles) else None)
    p, v = arrays['corrected_landmarks_m'], arrays['corrected_valid']
    errors = {}
    for name, (a, b) in BONES.items():
        mask = v[:, a] & v[:, b]
        errors[name] = float(1000 * np.max(np.abs(np.linalg.norm(p[mask,a]-p[mask,b],axis=1)-calibration['bone_length_m'][name]))) if mask.any() else None
    ages = arrays['segment_age_s'][status == HELD]
    return dict(frames=len(status), observed_fps=float((len(stamps)-1)*1e9/(stamps[-1]-stamps[0])),
                baseline_complete_fraction=float(baseline.all(axis=1).mean()),
                measured_complete_fraction=float((status == MEASURED).all(axis=1).mean()),
                available_complete_fraction=float((status != MISSING).all(axis=1).mean()),
                max_held_segment_age_s=float(ages.max()) if len(ages) else None,
                corrected_bone_max_error_mm=errors, segments=segments,
                global_root_translation_available=False, physics_validated=False)

"""Position-dominant GMR targets for calibrated MediaPipe skeletons.

No BVH rotation offsets, no recovered absolute translation, no physics control.
"""
import numpy as np
from .geometry import unit, quat_wxyz
from .skeleton import SEGMENT_NAMES, CHAINS
from .arm_recovery import matrix

IDX = {name: i for i, name in enumerate(SEGMENT_NAMES)}
REQUIRED = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
BODY_NAMES = ('pelvis', 'torso_link') + tuple(f'{side}_{part}' for side in CHAINS for part in ('shoulder_pitch_link', 'elbow_link', 'wrist_yaw_link', 'hip_pitch_link', 'knee_link', 'ankle_roll_link'))


def valid_intervals(arrays, min_frames=15, measured_only=False, max_gap_s=.25):
    """Half-open complete intervals; never bridge a dropout or recovery restart."""
    t = np.asarray(arrays['timestamp_ns'])
    n = len(t)
    if n < 2 or np.any(np.diff(t) <= 0) or min_frames < 2 or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError('Invalid timestamps or interval settings')
    if tuple(arrays['segment_names']) != SEGMENT_NAMES:
        raise ValueError('Unexpected segment ordering')
    p, q = arrays['corrected_landmarks_m'], arrays['segment_quat_wxyz']
    if p.shape != (n, 33, 3) or q.shape != (n, len(SEGMENT_NAMES), 4):
        raise ValueError('Unexpected skeleton shapes')
    good = np.asarray(arrays['segment_valid'], bool).all(axis=1)
    good &= np.isfinite(p[:, REQUIRED]).all(axis=(1, 2)) & np.isfinite(q).all(axis=(1, 2))
    good &= np.all(np.abs(np.linalg.norm(q, axis=-1)-1) < 1e-4, axis=1)
    if measured_only:
        if 'segment_status' not in arrays:
            raise ValueError('--measured-only requires filtered/recovered segment_status')
        good &= (arrays['segment_status'] == 1).all(axis=1)
    restart = np.asarray(arrays.get('segment_restart', np.zeros_like(arrays['segment_valid'])), bool).any(axis=1)
    starts, clips = None, []
    for i, valid in enumerate(good):
        split = i > 0 and (restart[i] or (t[i]-t[i-1])*1e-9 > max_gap_s)
        if starts is not None and (split or not valid):
            if i-starts >= min_frames:
                clips.append((starts, i))
            starts = None
        if valid and starts is None:
            starts = i
    if starts is not None and n-starts >= min_frames:
        clips.append((starts, n))
    return clips, good


def ik_config():
    """One GMR pass: positional chain endpoints, pelvis/torso/feet orientations.

    Targets already have robot-scale lengths. Proxy limb axial twist is ignored.
    """
    costs = {'pelvis': (100, 25), 'torso_link': (0, 20)}
    for side in CHAINS:
        costs.update({f'{side}_elbow_link': (15, 0), f'{side}_wrist_yaw_link': (25, 0),
                      f'{side}_knee_link': (15, 0), f'{side}_ankle_roll_link': (50, 10)})
    table = {name: [name, pos, rot, [0., 0., 0.], [1., 0., 0., 0.]] for name, (pos, rot) in costs.items()}
    return dict(robot_root_name='pelvis', human_root_name='pelvis', ground_height=0., human_height_assumption=1.,
                use_ik_match_table1=True, use_ik_match_table2=False, human_scale_table={name: 1. for name in table},
                ik_match_table1=table, ik_match_table2={})


class TargetAdapter:
    """Map measured limb directions to G1 lengths obtained from nominal FK."""
    def __init__(self, calibration, robot_pos, robot_rot, root_height_mode='ankle'):
        self.p = {k: np.asarray(robot_pos[k], float) for k in BODY_NAMES}
        self.r = {k: np.asarray(robot_rot[k], float) for k in ('pelvis', 'torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link')}
        self.mode = root_height_mode
        if self.mode not in ('ankle', 'fixed'):
            raise ValueError('Unknown root height mode')
        # Reconstruct the same neutral skeleton used by M4.3, in estimator coordinates.
        from .skeleton import SkeletonReconstructor
        recon = SkeletonReconstructor(calibration)
        neutral = recon.step(recon.neutral @ recon.rotation, np.isfinite(recon.neutral).all(axis=1))
        if not neutral['segment_valid'].all():
            raise ValueError('Incomplete neutral calibration')
        self.neutral = {name: matrix(neutral['segment_quat_wxyz'][IDX[name]]) for name in ('pelvis', 'torso', 'left_foot', 'right_foot')}
        self.root = self.p['pelvis'].copy()
        self.nominal_ankle_z = min(self.p[f'{s}_ankle_roll_link'][2] for s in CHAINS)
        self.neutral_p = neutral['corrected_landmarks_m']
        # Anchor height relative to the *human* neutral target mapped to robot lengths,
        # so neutral calibration does not acquire a spurious vertical offset.
        base = self._targets(self.neutral_p, neutral['segment_quat_wxyz'])
        self.base_ankle_z = min(base[f'{s}_ankle_roll_link'][0][2] for s in CHAINS)

    def _targets(self, landmarks, quats):
        def delta(name):
            return matrix(quats[IDX[name]]) @ self.neutral[name].T
        pelvis, torso = delta('pelvis'), delta('torso')
        root = self.root.copy()
        targets = {'pelvis': (root, quat_wxyz(pelvis @ self.r['pelvis'])),
                   'torso_link': (root + pelvis @ (self.p['torso_link']-root), quat_wxyz(torso @ self.r['torso_link']))}
        identity = np.array([1., 0., 0., 0.])
        for side, (s, e, w, h, k, a, *_rest) in CHAINS.items():
            shoulder, elbow, wrist, hip, knee, ankle = [f'{side}_{name}' for name in ('shoulder_pitch_link', 'elbow_link', 'wrist_yaw_link', 'hip_pitch_link', 'knee_link', 'ankle_roll_link')]
            shoulder_pos = targets['torso_link'][0] + torso @ (self.p[shoulder]-self.p['torso_link'])
            hip_pos = root + pelvis @ (self.p[hip]-root)
            def advance(origin, ra, rb, ia, ib):
                return origin + np.linalg.norm(self.p[rb]-self.p[ra])*unit(landmarks[ib]-landmarks[ia])
            ep = advance(shoulder_pos, shoulder, elbow, s, e)
            wp = advance(ep, elbow, wrist, e, w)
            kp = advance(hip_pos, hip, knee, h, k)
            ap = advance(kp, knee, ankle, k, a)
            targets.update({elbow: (ep, identity.copy()), wrist: (wp, identity.copy()), knee: (kp, identity.copy()),
                            ankle: (ap, quat_wxyz(delta(f'{side}_foot') @ self.r[ankle]))})
        return targets

    def frame(self, landmarks, quats):
        targets = self._targets(landmarks, quats)
        # Fixed horizontal pelvis, heuristic vertical displacement from lowest ankle.
        # This is NOT estimated global translation or contact detection.
        if self.mode == 'ankle':
            z = min(targets[f'{s}_ankle_roll_link'][0][2] for s in CHAINS)
            shift = self.base_ankle_z-z
        else:
            shift = 0.
        return {name: [pos + [0., 0., shift], q.copy()] for name, (pos, q) in targets.items()}

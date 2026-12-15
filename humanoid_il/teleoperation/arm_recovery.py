"""Causal arm-chain recovery from filtered skeleton targets (proxy rotations)."""
import numpy as np
from .geometry import unit, transport, quat_wxyz
from .skeleton import SEGMENT_NAMES, CHAINS
from .pose_filter import MISSING, MEASURED, HELD, angular_speed

RECOVERED, LIMITED = 3, 4
IDX = {name: i for i, name in enumerate(SEGMENT_NAMES)}


def matrix(q):
    w, x, y, z = unit(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def limited_swing(previous, target, max_angle):
    """Move local X along the shortest arc, transporting the proxy twist."""
    target = unit(target)
    x = previous[:, 0]
    angle = np.arccos(np.clip(x @ target, -1., 1.))
    if angle <= max_angle or angle < 1e-8:
        return transport(previous, target), False
    tangent = target - x * (x @ target)
    if np.linalg.norm(tangent) < 1e-8:
        tangent = previous[:, 1]
    direction = np.cos(max_angle)*x + np.sin(max_angle)*unit(tangent)
    return transport(previous, direction), True


class ArmRecovery:
    """Only observed arm directions refresh the bounded hold clock.

    Output local rotations follow the parent during gaps. On expiration the
    chain disappears; a subsequent observation starts a new tracking interval.
    A local swing rate cap is applied to every consecutive measured update.
    """
    def __init__(self, calibration, max_hold_s=.5, max_speed_deg_s=240.):
        if not np.isfinite(max_hold_s) or max_hold_s < 0 or not np.isfinite(max_speed_deg_s) or max_speed_deg_s <= 0:
            raise ValueError('Invalid hold or angular speed limit')
        self.hold, self.speed = float(max_hold_s), np.radians(max_speed_deg_s)
        self.lengths = calibration['bone_length_m']
        self.reset()

    def reset(self):
        self.local, self.seen, self.previous_q = {}, {}, {}
        self.last_stamp = None

    def step(self, row, stamp_ns):
        if not isinstance(stamp_ns, (int, np.integer)) or stamp_ns < 0 or (self.last_stamp is not None and stamp_ns <= self.last_stamp):
            raise ValueError('Expected increasing integer nanoseconds')
        dt = 0. if self.last_stamp is None else (stamp_ns-self.last_stamp)*1e-9
        out = {k: np.array(v, copy=True) for k, v in row.items()}
        p, q, pos = out['corrected_landmarks_m'], out['segment_quat_wxyz'], out['segment_pos_m']
        status, age = out['segment_status'], out['segment_age_s']
        observed = np.asarray(row['segment_status']) == MEASURED
        restart = np.zeros(len(SEGMENT_NAMES), bool)
        limited = np.zeros(len(SEGMENT_NAMES), bool)
        torso = IDX['torso']
        for side, (s, e, w, *_rest) in CHAINS.items():
            hands = [17,19,21] if side == 'left' else [18,20,22]
            p[[e,w,*hands]] = np.nan
            parent = torso
            for part, a, b in [('upper_arm',s,e), ('forearm',e,w)]:
                name = f'{side}_{part}'; i = IDX[name]
                status[i], age[i], q[i], pos[i] = MISSING, np.nan, np.nan, np.nan
                parent_ok = status[parent] != MISSING and np.isfinite(q[parent]).all() and np.isfinite(p[a]).all()
                if not parent_ok:
                    self.local.pop(name, None); self.seen.pop(name, None); self.previous_q.pop(name, None)
                    parent = i
                    continue
                rp = matrix(q[parent])
                elapsed = (stamp_ns-self.seen[name])*1e-9 if name in self.seen else np.inf
                fresh = observed[i] and np.isfinite(row['segment_quat_wxyz'][i]).all()
                # Do not rate-limit against expired or discontinuous state.
                prior = self.local.get(name) if dt <= max(.25,self.hold) and elapsed <= max(self.hold,dt)+1e-12 else None
                if fresh:
                    measured_r = matrix(row['segment_quat_wxyz'][i])
                    target = rp.T @ measured_r[:,0]
                    if prior is None:
                        local = rp.T @ measured_r
                        restart[i] = True
                    else:
                        local, limited[i] = limited_swing(prior, target, self.speed*dt)
                    self.seen[name] = int(stamp_ns)
                    status[i] = LIMITED if limited[i] or status[parent] == LIMITED else (RECOVERED if status[parent] in (HELD,RECOVERED) else MEASURED)
                    age[i] = age[parent]
                elif prior is not None and self.hold > 0 and elapsed <= self.hold+1e-12:
                    local = prior
                    status[i], age[i] = RECOVERED, max(elapsed, age[parent])
                else:
                    self.local.pop(name, None); self.seen.pop(name, None); self.previous_q.pop(name, None)
                    parent = i
                    continue
                self.local[name] = local
                r = rp @ local
                qq = quat_wxyz(r)
                if name in self.previous_q and qq @ self.previous_q[name] < 0:
                    qq = -qq
                self.previous_q[name] = qq
                q[i], pos[i] = qq, p[a]
                p[b] = p[a] + float(self.lengths[name])*r[:,0]
                if part == 'forearm' and fresh:
                    for j in hands:
                        if np.isfinite(row['corrected_landmarks_m'][[w,j]]).all():
                            offset = row['corrected_landmarks_m'][j]-row['corrected_landmarks_m'][w]
                            p[j] = p[w] + r @ measured_r.T @ offset
                parent = i
        self.last_stamp = int(stamp_ns)
        out['segment_valid'] = status != MISSING
        out['corrected_valid'] = np.isfinite(p).all(axis=1)
        out['input_segment_status'] = np.array(row['segment_status'], copy=True)
        out['segment_restart'] = restart
        out['segment_local_swing_limited'] = limited
        return out


def recover_motion(arrays, stamps, calibration, max_hold_s=.5, max_speed_deg_s=240.):
    keys = ('corrected_landmarks_m','corrected_valid','segment_pos_m','segment_quat_wxyz','segment_valid','segment_status','segment_age_s')
    if len(stamps) < 2 or any(len(arrays[k]) != len(stamps) for k in keys):
        raise ValueError('Expected aligned filtered skeleton with at least two frames')
    solver = ArmRecovery(calibration,max_hold_s,max_speed_deg_s)
    rows = [solver.step({k: arrays[k][i] for k in keys}, t) for i,t in enumerate(stamps)]
    return {**arrays, **{k: np.stack([row[k] for row in rows]) for k in rows[0]}}


def recovery_report(before, after, stamps, calibration):
    from .calibration import BONES
    s0,s1 = before['segment_status'],after['segment_status']
    dt = np.diff(stamps)*1e-9
    report = dict(frames=len(stamps), before_complete=float((s0!=MISSING).all(axis=1).mean()),
                  after_complete=float((s1!=MISSING).all(axis=1).mean()),
                  input_measured_complete=float((s0==MEASURED).all(axis=1).mean()), segments={})
    def p95(q, mask):
        a = angular_speed(q,dt,mask)
        return float(np.percentile(a,95)) if len(a) else None
    for i,name in enumerate(SEGMENT_NAMES):
        matched = (s0[:,i]==MEASURED)&(s1[:,i]!=MISSING)
        pairs = matched[1:] & matched[:-1]
        available = s1[:,i]!=MISSING
        all_pairs = available[1:] & available[:-1]
        report['segments'][name] = dict(measured=float((s0[:,i]==MEASURED).mean()), available=float(available.mean()),
            recovered=float((s1[:,i]==RECOVERED).mean()), limited_or_inherited=float((s1[:,i]==LIMITED).mean()),
            restarts=int(after['segment_restart'][:,i].sum()), matched_pairs=int(pairs.sum()),
            input_p95_deg_s=p95(before['segment_quat_wxyz'][:,i],pairs), output_p95_deg_s=p95(after['segment_quat_wxyz'][:,i],pairs),
            output_all_available_p95_deg_s=p95(after['segment_quat_wxyz'][:,i],all_pairs))
    p,v=after['corrected_landmarks_m'],after['corrected_valid']
    errors={}
    for name,(a,b) in BONES.items():
        m=v[:,a]&v[:,b]
        errors[name]=float(1000*np.max(np.abs(np.linalg.norm(p[m,a]-p[m,b],axis=1)-calibration['bone_length_m'][name]))) if m.any() else None
    report['corrected_bone_max_error_mm']=errors
    return report

"""Geometry-aware diagnostics for the spherical sole probes in the GMR G1 MJCF."""
import numpy as np


def foot_metrics(centers, rotations, radii, ground_z, fps, height_tol=0.02, vertical_tol=0.2):
    """Shapes: centers [T,F,P,3], rotations [T,F,P,3,3], radii [F,P].

    Slip measures displacement of the *same material point* initially at the
    sphere's lowest surface, not displacement of a changing contact location.
    No horizontal-speed criterion is used to select candidate stance intervals.
    """
    c, R, r = np.asarray(centers), np.asarray(rotations), np.asarray(radii)
    if c.ndim != 4 or c.shape[-1] != 3 or len(c) < 2 or R.shape != c.shape[:-1]+(3, 3) or r.shape != c.shape[1:3]:
        raise ValueError('Invalid probe array shapes')
    if not all(np.isfinite(x).all() for x in (c, R, r)) or np.any(r <= 0):
        raise ValueError('Invalid probe geometry')
    if not np.isfinite([ground_z, fps, height_tol, vertical_tol]).all() or min(fps, height_tol, vertical_tol) <= 0:
        raise ValueError('Invalid thresholds or fps')
    h = c[..., 2] - r - ground_z
    near = h <= height_tol
    vz = np.diff(h, axis=0)*fps
    stance = near[:-1] & near[1:] & (np.abs(vz) <= vertical_tol)
    offset = np.zeros(r.shape+(3,))
    offset[..., 2] = -r
    local = np.einsum('...ji,...j->...i', R[:-1], offset)
    end = c[1:] + np.einsum('...ij,...j->...i', R[1:], local)
    start = c[:-1] + offset
    speed = np.linalg.norm((end-start)[..., :2], axis=-1)*fps
    return dict(clearance=h, near_ground=near, stance_interval=stance, slip_speed=speed, vertical_speed=vz)


def summarize_feet(metrics, fps, penetration_tol=0.005, slip_tol=0.05):
    h, near, stance, speed = (metrics[k] for k in ('clearance', 'near_ground', 'stance_interval', 'slip_speed'))
    result = []
    for i in range(h.shape[1]):
        clearance = h[:, i].min(axis=1)
        valid = stance[:, i]
        values = speed[:, i][valid]
        supported = valid.any(axis=1)
        sliding = ((speed[:, i] > slip_tol) & valid).any(axis=1)
        result.append(dict(min_clearance_m=float(clearance.min()), max_clearance_m=float(clearance.max()),
                           max_penetration_m=float(max(0., -clearance.min())),
                           penetration_frames=int((clearance < -penetration_tol).sum()),
                           near_ground_fraction=float(near[:, i].any(axis=1).mean()),
                           stance_intervals=int(supported.sum()), candidate_stance_time_s=float(supported.sum()/fps),
                           support_probe_intervals=int(valid.sum()), sliding_intervals=int(sliding.sum()),
                           sliding_fraction_of_stance=float(sliding.sum()/supported.sum()) if supported.any() else None,
                           slip_rms_m_s=float(np.sqrt(np.mean(values**2))) if len(values) else None,
                           slip_p95_m_s=float(np.percentile(values, 95)) if len(values) else None,
                           slip_max_m_s=float(values.max()) if len(values) else None))
    return result


def penetration_pairs(contacts, geom_body, floor_id, foot_ids, tolerance):
    """Deduplicate penetrations by body pair, returning the deepest per pair.

    Contacts: (geom1, geom2, signed distance); native collision filters apply.
    Returns self and non-foot floor dictionaries.
    """
    self_pairs, floor_pairs = {}, {}
    for g1, g2, dist in contacts:
        if g1 < 0 or g2 < 0 or not np.isfinite(dist) or dist >= -tolerance:
            continue
        b1, b2 = int(geom_body[g1]), int(geom_body[g2])
        if floor_id in (g1, g2):
            other = g2 if g1 == floor_id else g1
            if other not in foot_ids and geom_body[other] != 0:
                b = int(geom_body[other])
                floor_pairs[b] = max(floor_pairs.get(b, 0.), -float(dist))
        elif b1 != 0 and b2 != 0 and b1 != b2:
            pair = tuple(sorted((b1, b2)))
            self_pairs[pair] = max(self_pairs.get(pair, 0.), -float(dist))
    return self_pairs, floor_pairs

"""Review existing M2 audits and propose a conservative contiguous crop per clip."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from humanoid_il.motion.reference import load_reference, sha256


def choose_crop(bad, supported, distance, lo, hi, min_frames, fps, min_support, min_speed):
    """Longest eligible crop, ties by support then path speed. No wrapping or repair."""
    n = len(bad)
    if supported.shape != (n-1,) or distance.shape != (n-1,) or not 0 <= lo < hi <= n:
        raise ValueError('Invalid crop arrays or bounds')
    bad_prefix = np.r_[0, np.cumsum(bad.astype(int))]
    support_prefix = np.r_[0, np.cumsum(supported.astype(int))]
    distance_prefix = np.r_[0., np.cumsum(distance)]
    best, rank = None, None
    for start in range(lo, hi-min_frames+1):
        ends = np.arange(start+min_frames, hi+1)
        intervals = ends-start-1
        support = (support_prefix[ends-1]-support_prefix[start])/intervals
        speed = (distance_prefix[ends-1]-distance_prefix[start])*fps/intervals
        valid = (bad_prefix[ends] == bad_prefix[start]) & (support >= min_support) & (speed >= min_speed)
        if valid.any():
            j = np.flatnonzero(valid)[-1]
            end = int(ends[j])
            score = (end-start, float(support[j]), float(speed[j]))
            if rank is None or score > rank:
                rank = score
                best = dict(start_frame=start, end_frame=end, frames=end-start, candidate_support=float(support[j]),
                            mean_horizontal_path_speed_m_s=float(speed[j]))
    return best


def review(entry, manifest, audit_dir, args):
    bundle = (manifest.parent/entry['path']).resolve()
    path = bundle/'reference.npz'
    ref = load_reference(path)
    n, fps = len(ref['joint_pos']), float(ref['fps'])
    report = json.loads((audit_dir/'quality.json').read_text())
    if report.get('schema') != 'humanoidil_motion_quality_v1' or report['reference_sha256'] != sha256(path) or report['frames'] != n or report['fps'] != fps:
        raise ValueError(f"{entry['name']}: audit/reference mismatch")
    model_hash = json.loads((bundle/'metadata.json').read_text())['gmr_model_sha256']
    if report['model_sha256'] != model_hash:
        raise ValueError(f"{entry['name']}: audit model mismatch")
    thresholds = report['thresholds']
    if thresholds != dict(contact_height_m=.02, vertical_speed_m_s=.2, penetration_m=.005, slip_speed_m_s=.05,
                          collision_depth_m=.002, joint_limit_rad=1e-5):
        raise ValueError('Expected original M2 audit thresholds; rerun audit consistently')
    if report['joints'].get('velocity_violation_segments') != 0:
        raise ValueError(f"{entry['name']}: missing velocity audit or violations; inspect before selecting crops")
    with np.load(audit_dir/'quality.npz', allow_pickle=False) as d:
        clearance, stance, slip = d['clearance'], d['stance_interval'], d['slip_speed']
        self_depth, floor_depth, joint_bad = d['self_collision_depth'], d['nonfoot_floor_depth'], d['joint_limit_violation']
    if (clearance.shape != (n, 2, 4) or stance.shape != (n-1, 2, 4) or any(x.shape != (n,) for x in (self_depth, floor_depth, joint_bad))
            or slip.shape != stance.shape or not all(np.isfinite(x).all() for x in (clearance, stance, slip, self_depth, floor_depth, joint_bad))):
        raise ValueError('Invalid audit array dimensions or values')
    # Reject collisions recorded above M2 threshold, deep penetration and incompatible low root poses.
    bad = (self_depth > 0) | (floor_depth > 0) | joint_bad.astype(bool) | (clearance.min(axis=(1,2)) < -.005) | (ref['root_pos_w'][:,2] < .40)
    supported = stance.astype(bool).any(axis=(1,2))
    distance = np.linalg.norm(np.diff(ref['root_pos_w'][:,:2], axis=0), axis=1)
    lo, hi = entry.get('start_frame', 0), entry.get('end_frame', n)
    selection = choose_crop(bad, supported, distance, lo, hi, max(args.min_frames,args.episode_steps+1), fps, args.min_support, args.min_speed)
    if selection is not None:
        a, b = selection['start_frame'], selection['end_frame']
        selected_stance, selected_slip = stance[a:b-1].astype(bool), slip[a:b-1]
        foot_supported = selected_stance.any(axis=2)
        unsupported = ~foot_supported.any(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, unsupported, False].astype(int)))
        selection['longest_no_candidate_support_s'] = float((edges[1::2]-edges[::2]).max()/fps) if len(edges) else 0.
        selection['feet'] = []
        for i, foot in enumerate(('left', 'right')):
            values = selected_slip[:, i][selected_stance[:, i]]
            count = int(foot_supported[:, i].sum())
            sliding = ((selected_slip[:, i] > .05) & selected_stance[:, i]).any(axis=1)
            selection['feet'].append(dict(foot=foot, support_intervals=count, min_clearance_m=float(clearance[a:b,i].min()),
                                          sliding_fraction=float(sliding.sum()/count) if count else None,
                                          slip_p95_m_s=float(np.percentile(values,95)) if len(values) else None))
    return dict(name=entry['name'], path=entry['path'], audit=str(audit_dir), original_crop=[lo,hi],
                rejected_frames=int(bad[lo:hi].sum()), candidate_support=float(supported[lo:hi-1].mean()),
                reference_sha256=report['reference_sha256'], model_sha256=model_hash, mujoco_version=report['mujoco_version'],
                proposed_crop=selection, status='candidate' if selection else 'excluded_no_eligible_crop')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--audit', action='append', required=True, metavar='NAME=DIR', help='Repeat once per manifest motion')
    p.add_argument('--output', type=Path, required=True, help='New candidate manifest')
    p.add_argument('--report', type=Path, required=True, help='New review JSON')
    p.add_argument('--episode-steps', type=int, default=200)
    p.add_argument('--min-frames', type=int, default=301)
    p.add_argument('--min-support', type=float, default=.5)
    p.add_argument('--min-speed', type=float, default=.1)
    args = p.parse_args()
    if (args.episode_steps < 1 or args.min_frames < 2 or not 0 <= args.min_support <= 1 or not np.isfinite(args.min_speed) or args.min_speed < 0
            or args.output.exists() or args.report.exists() or args.output.resolve() == args.report.resolve()):
        p.error('Invalid thresholds or non-fresh output/report')
    audits = {}
    for pair in args.audit:
        name, sep, path = pair.partition('=')
        if not sep or name in audits or not path:
            p.error('Expected unique NAME=DIR assignments')
        audits[name] = Path(path)
    spec = json.loads(args.manifest.read_text())
    if spec['format'] != 'humanoidil_motion_library_v1' or set(audits) != {x['name'] for x in spec['motions']}:
        p.error('Provide one audit directory for each manifest motion')
    rows = [review(x, args.manifest, audits[x['name']], args) for x in spec['motions']]
    if len({(r['model_sha256'],r['mujoco_version']) for r in rows}) != 1:
        raise ValueError('Audit model/version mismatch across clips')
    selected = []
    for row in rows:
        c = row['proposed_crop']
        if c:
            relative = os.path.relpath((args.manifest.parent/row['path']).resolve(), args.output.parent.resolve())
            selected.append(dict(name=row['name'], path=relative, start_frame=c['start_frame'], end_frame=c['end_frame']))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(dict(status='review_required', min_frames=max(args.min_frames,args.episode_steps+1), min_support=args.min_support,
                                          min_speed_m_s=args.min_speed, clips=rows), indent=2, allow_nan=False)+'\n')
    if len(selected) < 2:
        raise RuntimeError(f'Fewer than two eligible clips. Review {args.report}; do not train yet.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(format=spec['format'], motions=selected), indent=2)+'\n')
    print(f'{len(selected)}/{len(rows)} candidate crops saved to {args.output}; inspect {args.report} and videos before training')


if __name__ == '__main__':
    main()

"""Compare motion audits from the repository root; no simulator required."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_audit(folder, root):
    report = json.loads((folder / 'quality.json').read_text())
    if report['schema'] != 'humanoidil_motion_quality_v1':
        raise ValueError(f'{folder}: unsupported audit schema')
    ref_path = root / report['reference']
    if digest(ref_path) != report['reference_sha256']:
        raise ValueError(f'{folder}: reference hash mismatch')
    fps, n = float(report['fps']), int(report['frames'])
    with np.load(folder / 'quality.npz', allow_pickle=False) as data:
        stance = data['stance_interval']
        if stance.shape != (n-1, 2, 4) or stance.dtype.kind != 'b' or not np.isclose(float(data['fps']), fps):
            raise ValueError(f'{folder}: unexpected stance shape, dtype or FPS')
        support = stance.any(axis=2).sum(axis=1)
    with np.load(ref_path, allow_pickle=False) as ref:
        p = ref['root_pos_w'][:, :2].astype(float)
        if p.shape != (n, 2) or not np.isfinite(p).all() or not np.isclose(float(ref['fps']), fps):
            raise ValueError(f'{folder}: reference shape or FPS mismatch')
    if n < 2 or fps <= 0:
        raise ValueError(f'{folder}: invalid duration')
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps
    left, right = (report['feet'][f'{side}_ankle_roll_link'] for side in ('left', 'right'))
    collision, joints = report['collision'], report['joints']
    row = dict(clip=ref_path.parent.name, duration=(n-1)/fps, speed=float(speed.mean()),
               path=float(speed.sum()/fps), displacement=float(np.linalg.norm(p[-1]-p[0])),
               no_support=float((support == 0).mean()), single=float((support == 1).mean()),
               double=float((support == 2).mean()), left=left, right=right,
               collision_fraction=collision['self_collision_frames']/n,
               collision_depth=collision['max_self_depth_above_threshold_m'],
               nonfoot=collision['nonfoot_floor_frames'], joint_bad=joints['violation_frames'],
               velocity_bad=joints.get('velocity_violation_segments'),
               max_joint_speed=joints['max_segment_speed_rad_s'])
    signature = {k: report[k] for k in ('schema', 'model_sha256', 'mujoco_version', 'fps', 'ground_z_m', 'thresholds')}
    signature['velocity_limits'] = {name: j.get('velocity_limit_rad_s') for name, j in joints['joints'].items()}
    return row, signature


def check_signatures(signatures):
    first = signatures[0]
    return [f'{i+1}: {key} differs ({value!r} vs {first[key]!r})'
            for i, sig in enumerate(signatures[1:], 1) for key, value in sig.items() if value != first[key]]


def markdown(rows):
    def fmt(x, pattern):
        return 'N/A' if x is None else format(x, pattern)
    def foot(key, pattern, scale=1):
        def pair(r):
            values = [r[s][key] for s in ('left', 'right')]
            return ' / '.join(fmt(None if v is None else v*scale, pattern) for v in values)
        return pair
    metrics = [
        ('Duration (s)', lambda r: fmt(r['duration'], '.2f')),
        ('Mean horizontal speed (m/s)', lambda r: fmt(r['speed'], '.3f')),
        ('Horizontal path length (m)', lambda r: fmt(r['path'], '.3f')),
        ('Net horizontal displacement (m)', lambda r: fmt(r['displacement'], '.3f')),
        ('No candidate support', lambda r: fmt(r['no_support'], '.1%')),
        ('Single candidate support', lambda r: fmt(r['single'], '.1%')),
        ('Double candidate support', lambda r: fmt(r['double'], '.1%')),
        ('Native touching L/R', foot('native_touch_fraction', '.1%')),
        ('Min clearance L/R (mm)', foot('min_clearance_m', '.2f', 1000)),
        ('Max penetration L/R (mm)', foot('max_penetration_m', '.2f', 1000)),
        ('Sliding fraction L/R', foot('sliding_fraction_of_stance', '.1%')),
        ('RMS slip L/R (m/s)', foot('slip_rms_m_s', '.3f')),
        ('P95 slip L/R (m/s)', foot('slip_p95_m_s', '.3f')),
        ('Max slip L/R (m/s)', foot('slip_max_m_s', '.3f')),
        ('Self-collision frames', lambda r: fmt(r['collision_fraction'], '.2%')),
        ('Max self-collision depth (mm)', lambda r: fmt(r['collision_depth']*1000, '.2f')),
        ('Non-foot floor frames', lambda r: str(r['nonfoot'])),
        ('Joint limit violation frames', lambda r: str(r['joint_bad'])),
        ('Velocity violation segments', lambda r: fmt(r['velocity_bad'], 'd')),
        ('Max joint segment speed (rad/s)', lambda r: fmt(r['max_joint_speed'], '.3f')),
    ]
    lines = ['| Metric | ' + ' | '.join(r['clip'] for r in rows) + ' |',
             '|---|' + '---:|'*len(rows)]
    lines += ['| ' + name + ' | ' + ' | '.join(fn(r) for r in rows) + ' |' for name, fn in metrics]
    return '\n'.join(lines) + '\n\nCandidate support is geometric, not measured force. L/R = left/right. No automatic ranking or dynamic feasibility claim.\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audits', nargs='+', type=Path, help='Audit directories containing quality.json and quality.npz')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='Root used to resolve saved reference paths')
    parser.add_argument('--output', type=Path, help='Optional new Markdown report')
    parser.add_argument('--allow-mismatch', action='store_true', help='Exploratory comparison only; label configuration differences')
    args = parser.parse_args()
    try:
        if len(args.audits) < 2:
            raise ValueError('Supply at least two audits')
        rows, signatures = zip(*(read_audit(p, args.root) for p in args.audits))
        mismatches = check_signatures(signatures)
        if mismatches and not args.allow_mismatch:
            raise ValueError('Audit configurations differ:\n' + '\n'.join(mismatches))
        prefix = '# Motion quality comparison\n\n'
        if mismatches:
            prefix += '**Exploratory only: incompatible audit settings.**\n\n' + '\n'.join('- '+m for m in mismatches) + '\n\n'
        prefix += f"MuJoCo (first audit): {signatures[0]['mujoco_version']}\n\nThresholds (first audit): `{json.dumps(signatures[0]['thresholds'], sort_keys=True)}`\n\n"
        result = prefix + markdown(rows)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x') as f:
                f.write(result)
        print(result)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

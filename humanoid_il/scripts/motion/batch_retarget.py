"""Plan, process and curate LAFAN1 references for shared G1 multi-skill PPO."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from humanoid_il.motion.reference import load_reference, sha256
from humanoid_il.scripts.motion.select_motion_crops import review

SKILLS = ('walk', 'run', 'aiming', 'dance')
# Geometric screening heuristics, not contact-force or dynamic feasibility tests.
RULES = {'walk': (.50, .10), 'run': (.15, .35), 'aiming': (.65, 0.), 'dance': (.30, 0.)}
SCHEMA = 'humanoidil_multiskill_plan_v1'
MANIFEST = 'humanoidil_motion_library_v1'
PATTERN = re.compile(r'^(walk|run|aiming|dance)\d+_subject\d+$', re.I)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def skill_of(name):
    match = PATTERN.fullmatch(name)
    if not match:
        raise ValueError(f'Unsupported LAFAN1 sequence name: {name}')
    return match.group(1).lower()


def ranked(items, seed):
    return sorted(items, key=lambda r: hashlib.sha256(f"{seed}:{r['source_sha256']}".encode()).hexdigest())


def split_candidates(candidates, seeds, seed, train_candidates, heldout_candidates, quota):
    """Reserve whole source clips before curation; never split adjacent windows."""
    seen = {r['source_sha256'] for r in seeds}
    if len(seen) != len(seeds):
        raise ValueError('Duplicate seed source clips')
    rows = list(seeds)
    for skill in SKILLS:
        pool = ranked([r for r in candidates if r['skill'] == skill and r['source_sha256'] not in seen], seed)
        # Prefer held-out availability but preserve enough potential training clips.
        need = max(0, quota-sum(r['skill'] == skill for r in seeds))
        available = max(0, len(pool)-need)
        # When possible leave one additional training candidate as a quality-screening reserve.
        if need and available > 1:
            available -= 1
        n_hold = min(heldout_candidates, available)
        rows.extend(dict(r, split='heldout') for r in pool[:n_hold])
        if need:
            rows.extend(dict(r, split='train') for r in pool[n_hold:n_hold+train_candidates])
    if len({r['source_sha256'] for r in rows}) != len(rows) or len({r['name'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source or name in plan')
    return rows


def make_plan(args):
    root = args.batch_root.resolve()
    if root.exists():
        raise FileExistsError(f'Use a fresh batch root: {root}')
    gmr = args.gmr.resolve()
    revision = subprocess.check_output(['git', '-C', str(gmr), 'rev-parse', 'HEAD'], text=True).strip()
    model = gmr/'assets/unitree_g1/g1_mocap_29dof.xml'
    deploy = args.deployment_info.resolve()
    model_hash, deploy_hash = sha256(model), sha256(deploy)
    seeds = []
    if args.seed_manifest:
        manifest = args.seed_manifest.resolve()
        spec = read(manifest)
        if spec['format'] != MANIFEST:
            raise ValueError('Invalid seed manifest')
        for entry in spec['motions']:
            bundle = (manifest.parent/entry['path']).resolve()
            meta = read(bundle/'metadata.json')
            if meta['gmr_model_sha256'] != model_hash or meta['deployment_info_sha256'] != deploy_hash:
                raise ValueError(f"Seed {entry['name']} uses different GMR model or deployment metadata")
            if meta.get('gmr_revision') and meta['gmr_revision'] != revision:
                raise ValueError(f"Seed {entry['name']} uses different GMR revision")
            skill = skill_of(entry['name'])
            ref = load_reference(bundle/'reference.npz')
            n = len(ref['joint_pos'])
            lo, hi = entry.get('start_frame', 0), entry.get('end_frame', n)
            if not 0 <= lo < hi <= n:
                raise ValueError('Invalid seed crop')
            seeds.append(dict(name=entry['name'], skill=skill, split='train', seed=True, bundle=str(bundle),
                              source_sha256=meta['source_sha256'], start_frame=lo, end_frame=hi,
                              seed_reference_sha256=sha256(bundle/'reference.npz'),
                              seed_skeleton_sha256=sha256(bundle/'skeletons.npz')))
    candidates, hashes, names = [], set(), set()
    for path in sorted(args.raw_root.resolve().rglob('*')):
        if not path.is_file() or path.suffix.lower() != '.bvh' or not PATTERN.fullmatch(path.stem):
            continue
        digest, name = sha256(path), path.stem.lower()
        if digest in hashes:
            continue  # exact source duplicates are not independent clips
        if name in names:
            raise ValueError(f'Different BVH files share a name: {name}')
        hashes.add(digest)
        names.add(name)
        candidates.append(dict(name=name, skill=skill_of(name), seed=False, source=str(path.resolve()),
                               source_sha256=digest, bundle=str(root/'bundles'/name)))
    if not candidates:
        raise ValueError('No supported LAFAN1 BVH files found')
    rows = split_candidates(candidates, seeds, args.seed, args.train_candidates, args.heldout_candidates, args.clips_per_skill)
    for row in rows:
        row['audit'] = str(root/'audits'/row['name'])
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(schema=SCHEMA, gmr=str(gmr), gmr_revision=revision, model=str(model), model_sha256=model_hash,
                deployment_info=str(deploy), deployment_info_sha256=deploy_hash, max_source_frames=args.max_source_frames,
                seed=args.seed, clips_per_skill=args.clips_per_skill, rows=rows)
    write(root/'plan.json', plan)
    print(json.dumps(dict(plan=str(root/'plan.json'), discovered=len(candidates), selected=[{k:r[k] for k in ('name','skill','split','seed')} for r in rows]), indent=2))


def validate_plan(plan):
    if plan.get('schema') != SCHEMA or not plan['rows']:
        raise ValueError('Invalid plan')
    rows = plan['rows']
    if len({r['source_sha256'] for r in rows}) != len(rows) or len({r['name'] for r in rows}) != len(rows):
        raise ValueError('Plan has duplicate source or name')
    for r in rows:
        if skill_of(r['name']) != r['skill'] or r['split'] not in ('train', 'heldout') or (r['seed'] and r['split'] != 'train'):
            raise ValueError('Invalid planned skill or split')


def check_bundle(row, plan):
    bundle = Path(row['bundle'])
    meta = read(bundle/'metadata.json')
    for key, expected in [('source_sha256', row['source_sha256']), ('gmr_model_sha256', plan['model_sha256']),
                          ('deployment_info_sha256', plan['deployment_info_sha256'])]:
        if meta.get(key) != expected:
            raise ValueError(f'{bundle}: {key} mismatch')
    if row['seed']:
        if sha256(bundle/'reference.npz') != row['seed_reference_sha256'] or sha256(bundle/'skeletons.npz') != row['seed_skeleton_sha256']:
            raise ValueError('Seed reference or skeleton changed')
    else:
        if meta.get('gmr_revision') != plan['gmr_revision']:
            raise ValueError('Retargeted GMR revision mismatch')
        cap = plan['max_source_frames']
        expected_frames = min(cap, meta['source_frames']) if cap else meta['source_frames']
        if meta['processed_frames'] != expected_frames:
            raise ValueError('Retargeted frame count differs from plan')
    ref = load_reference(bundle/'reference.npz')
    if float(ref['fps']) != 50 or not (bundle/'skeletons.npz').is_file():
        raise ValueError('Expected 50 Hz complete motion bundle')
    return ref


def check_audit(row, plan, ref):
    path = Path(row['audit'])
    q = read(path/'quality.json')
    if (q['reference_sha256'] != sha256(Path(row['bundle'])/'reference.npz') or q['model_sha256'] != plan['model_sha256']
            or q['frames'] != len(ref['joint_pos']) or q['fps'] != float(ref['fps']) or not (path/'quality.npz').is_file()):
        raise ValueError('Audit provenance or dimensions mismatch')
    return q


def call(module, flags, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as f:
        command = [sys.executable, '-m', module, *map(str, flags)]
        f.write('\n'+repr(command)+'\n')
        f.flush()
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)


def process(args):
    plan = read(args.plan)
    validate_plan(plan)
    if sha256(plan['model']) != plan['model_sha256'] or sha256(plan['deployment_info']) != plan['deployment_info_sha256']:
        raise ValueError('Model or deployment metadata changed since planning')
    revision = subprocess.check_output(['git', '-C', plan['gmr'], 'rev-parse', 'HEAD'], text=True).strip()
    if revision != plan['gmr_revision']:
        raise ValueError('GMR revision changed since planning')
    rows, root = [], args.plan.resolve().parent
    for row in plan['rows']:
        bundle, audit = Path(row['bundle']), Path(row['audit'])
        name = row['name']
        status = dict(name=name, skill=row['skill'], split=row['split'])
        try:
            if not row['seed'] and sha256(row['source']) != row['source_sha256']:
                raise ValueError('Raw BVH changed since planning')
            if not bundle.exists():
                if row['seed']:
                    raise FileNotFoundError(bundle)
                flags = ['--bvh', row['source'], '--output', bundle, '--deployment-info', plan['deployment_info'],
                         '--gmr-revision', revision, '--fps', '50']
                if plan['max_source_frames']:
                    flags += ['--max-frames', plan['max_source_frames']]
                call('humanoid_il.scripts.motion.retarget_bvh', flags, root/'logs'/f'{name}_retarget.log')
            ref = check_bundle(row, plan)
            if not audit.exists():
                flags = ['--motion', bundle, '--model', plan['model'], '--deployment-info', plan['deployment_info'], '--output', audit]
                if args.plot:
                    flags.append('--plot')
                call('humanoid_il.scripts.motion.audit_motion', flags, root/'logs'/f'{name}_audit.log')
            q = check_audit(row, plan, ref)
            status.update(status='complete', frames=len(ref['joint_pos']), velocity_violation_segments=q['joints'].get('velocity_violation_segments'))
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            status.update(status='failed', error=str(exc))
        rows.append(status)
        print(json.dumps(status), flush=True)
        write(root/'process_report.json', dict(status='running', clips=rows), replace=True)
    failed = sum(r['status'] != 'complete' for r in rows)
    write(root/'process_report.json', dict(status='failed' if failed else 'complete', clips=rows), replace=True)
    if failed:
        raise RuntimeError(f'{failed} clip(s) failed; see {root}/logs and process_report.json. Valid completed outputs can be reused.')


def review_row(row, plan, args):
    ref = check_bundle(row, plan)
    q = check_audit(row, plan, ref)
    out = dict(name=row['name'], skill=row['skill'], split=row['split'], seed=row['seed'], source_sha256=row['source_sha256'],
               reference_sha256=q['reference_sha256'], skeleton_sha256=sha256(Path(row['bundle'])/'skeletons.npz'),
               mujoco_version=q['mujoco_version'], bundle=row['bundle'])
    velocity = q['joints'].get('velocity_violation_segments')
    if velocity is None:
        raise ValueError('Missing velocity audit')
    if velocity:
        return dict(out, status='excluded_velocity_violations', velocity_violation_segments=velocity)
    support, speed = RULES[row['skill']]
    settings = SimpleNamespace(min_frames=args.min_frames, episode_steps=args.episode_steps, min_support=support, min_speed=speed)
    # Existing review() resolves paths relative to manifest; absolute bundle path is valid.
    entry = dict(name=row['name'], path=row['bundle'])
    if row['seed']:
        entry.update(start_frame=row['start_frame'], end_frame=row['end_frame'])
    result = review(entry, args.plan, Path(row['audit']), settings)
    crop = result['proposed_crop']
    out.update(status=result['status'], quality=result, min_support=support, min_speed_m_s=speed)
    if crop is None:
        return out
    a, b = crop['start_frame'], crop['end_frame']
    # Preserve the exact previously evaluated walking baseline, never silently change its crop.
    if row['seed'] and (a, b) != (row['start_frame'], row['end_frame']):
        return dict(out, status='excluded_seed_crop_changed')
    activity = float(np.sqrt(np.mean(np.square(ref['joint_vel'][a:b].astype(np.float64)))))
    crop['joint_velocity_rms_rad_s'] = activity
    # Stationary aiming can be valid, but reject effectively static motion for this tracking experiment.
    if activity < args.min_joint_activity:
        return dict(out, status='excluded_low_joint_activity')
    if crop['longest_no_candidate_support_s'] > (1.0 if row['skill'] == 'run' else .8):
        out['review_warning'] = 'Long geometric no-support interval: inspect motion; not a force/contact measurement.'
    return out


def select_rows(rows, skills, quota, heldout_quota):
    selected = {'train': [], 'heldout': []}
    shortages = []
    for split, count in [('train', quota), ('heldout', heldout_quota)]:
        for skill in skills:
            eligible = [r for r in rows if r['skill'] == skill and r['split'] == split and r['status'] == 'candidate']
            # Keep the validated seeds; then prefer longer crops, support as tie-breaker, deterministic name.
            def key(r):
                c = r['quality']['proposed_crop']
                return (not r['seed'], -c['frames'], -c['candidate_support'], r['name'])
            eligible.sort(key=key)
            selected[split].extend(eligible[:count])
            if len(eligible) < count:
                shortages.append(dict(split=split, skill=skill, required=count, eligible=len(eligible)))
    return selected, shortages


def manifest_for(rows, path):
    entries = []
    for r in rows:
        c = r['quality']['proposed_crop']
        entries.append(dict(name=r['name'], path=os.path.relpath(r['bundle'], path.parent.resolve()),
                            start_frame=c['start_frame'], end_frame=c['end_frame']))
    return dict(format=MANIFEST, motions=entries)


def curate(args):
    plan = read(args.plan)
    validate_plan(plan)
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [review_row(r, plan, args) for r in plan['rows'] if r['skill'] in args.skills]
    if len({read(Path(r['bundle'])/'metadata.json')['gmr_config_sha256'] for r in rows}) != 1:
        raise ValueError('Mixed GMR IK config hashes')
    if len({r['mujoco_version'] for r in rows}) != 1:
        raise ValueError('Mixed MuJoCo audit versions')
    selected, shortages = select_rows(rows, args.skills, args.clips_per_skill, args.heldout_per_skill)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(schema='humanoidil_multiskill_review_v1', status='review_required', plan_sha256=sha256(args.plan), skills=args.skills,
                episode_steps=args.episode_steps, min_frames=max(args.min_frames,args.episode_steps+1),
                min_joint_activity=args.min_joint_activity, clips_per_skill=args.clips_per_skill,
                heldout_per_skill=args.heldout_per_skill, rules={s: dict(min_support=RULES[s][0], min_speed_m_s=RULES[s][1]) for s in args.skills},
                shortages=shortages, clips=rows, selected={}, manifests={})
    for split in ('train', 'heldout'):
        info['selected'][split] = [r['name'] for r in selected[split]]
        # No unbalanced training manifest. Held-out shortages are reported independently.
        if selected[split] and not any(r['split'] == split for r in shortages):
            path = args.output/f'library_{split}.json'
            write(path, manifest_for(selected[split], path))
            info['manifests'][split] = dict(file=path.name, sha256=sha256(path))
    if 'train' not in info['manifests']:
        info['status'] = 'blocked_training_quota'
    write(args.output/'review.json', info)
    print(json.dumps(dict(status=info['status'], selected=info['selected'], shortages=shortages, manifests=info['manifests']), indent=2))


def preview(args):
    """Privately render selected crops at their original reference cadence."""
    from humanoid_il.scripts.motion.train_multiskill import validated_manifest
    manifest, _, rows = validated_manifest(args.review, args.split)
    entries = read(manifest)['motions']
    if args.name:
        entries = [e for e in entries if e['name'] == args.name]
        if not entries:
            raise ValueError('Requested name not in selected split')
    model_hash = sha256(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    for entry in entries:
        name = entry['name']
        row = rows[name]
        if row['quality']['model_sha256'] != model_hash:
            raise ValueError('Preview MJCF differs from audited model')
        ref = load_reference(manifest.parent/entry['path']/'reference.npz')
        a, b = entry['start_frame'], entry['end_frame']
        fields = ('root_pos_w', 'root_quat_wxyz', 'joint_pos', 'joint_vel', 'root_lin_vel_w', 'root_ang_vel_w')
        # Temporary sliced reference for visualization only. Training still uses original frame indices.
        ref = dict(ref)
        for key in fields:
            ref[key] = ref[key][a:b]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'reference.npz'
            np.savez_compressed(path, **ref)
            print(f'[preview] {name} [{a}, {b})', flush=True)
            subprocess.run([sys.executable, '-m', 'humanoid_il.scripts.motion.play_mujoco', '--motion', str(path),
                            '--model', str(args.model.resolve()), '--record-video', str(args.output/f'{name}.mp4'),
                            '--video-fps', str(args.video_fps)], env=dict(os.environ, MUJOCO_GL=args.gl), check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('plan')
    a.add_argument('--raw-root', type=Path, required=True)
    a.add_argument('--batch-root', type=Path, required=True)
    a.add_argument('--seed-manifest', type=Path)
    a.add_argument('--gmr', type=Path, default=Path('../GMR'))
    a.add_argument('--deployment-info', type=Path, default=Path('deployment_info.json'))
    a.add_argument('--max-source-frames', type=int, default=600, help='0 = entire source clip')
    a.add_argument('--seed', type=int, default=42)
    a.add_argument('--train-candidates', type=int, default=4)
    a.add_argument('--heldout-candidates', type=int, default=2)
    a.add_argument('--clips-per-skill', type=int, default=2)
    b = sub.add_parser('process')
    b.add_argument('--plan', type=Path, required=True)
    b.add_argument('--plot', action='store_true')
    c = sub.add_parser('curate')
    c.add_argument('--plan', type=Path, required=True)
    c.add_argument('--output', type=Path, required=True)
    c.add_argument('--skills', nargs='+', choices=SKILLS, default=list(SKILLS))
    c.add_argument('--clips-per-skill', type=int, default=2)
    c.add_argument('--heldout-per-skill', type=int, default=1)
    c.add_argument('--episode-steps', type=int, default=200)
    c.add_argument('--min-frames', type=int, default=301)
    c.add_argument('--min-joint-activity', type=float, default=.05)
    d = sub.add_parser('preview')
    d.add_argument('--review', type=Path, required=True)
    d.add_argument('--split', choices=('train','heldout'), default='train')
    d.add_argument('--name')
    d.add_argument('--model', type=Path, default=Path('../GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    d.add_argument('--output', type=Path, required=True)
    d.add_argument('--video-fps', type=int, default=25)
    d.add_argument('--gl', choices=('egl','osmesa','glfw'), default='egl')
    args = p.parse_args()
    if args.command == 'plan':
        if (args.max_source_frames != 0 and args.max_source_frames < 2) or min(args.train_candidates,args.clips_per_skill) < 1 or args.heldout_candidates < 0:
            p.error('Invalid frame cap or candidate counts')
        make_plan(args)
    elif args.command == 'process':
        process(args)
    elif args.command == 'preview':
        if not 1 <= args.video_fps <= 50:
            p.error('Invalid video fps')
        preview(args)
    else:
        if (len(set(args.skills)) != len(args.skills) or len(args.skills) < 2 or min(args.clips_per_skill,args.episode_steps) < 1
                or args.heldout_per_skill < 1 or args.min_frames < 2 or not np.isfinite(args.min_joint_activity) or args.min_joint_activity < 0):
            p.error('Invalid skills, quotas or screening thresholds')
        curate(args)


if __name__ == '__main__':
    main()

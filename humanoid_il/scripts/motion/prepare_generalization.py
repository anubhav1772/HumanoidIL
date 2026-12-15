"""M3.3.2: prepare source-disjoint and continuous-horizon evaluation manifests (no training)."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from humanoid_il.motion.reference import load_reference, sha256
from humanoid_il.scripts.motion.batch_retarget import (MANIFEST, PATTERN, SKILLS, manifest_for, ranked,
    read, review_row, skill_of, validate_plan, write)

SCHEMA = 'humanoidil_generalization_suite_v1'


def relative(path, parent):
    return os.path.relpath(Path(path).resolve(), Path(parent).resolve())


def identities(manifest):
    """Identity includes whole BVH hash, exact reference/skeleton hashes and crop."""
    manifest = Path(manifest)
    spec = read(manifest)
    if spec.get('format') != MANIFEST or not spec['motions']:
        raise ValueError('Expected nonempty motion library')
    rows = []
    for e in spec['motions']:
        bundle = (manifest.parent/e['path']).resolve()
        meta = read(bundle/'metadata.json')
        ref = load_reference(bundle/'reference.npz')
        lo, hi = e.get('start_frame', 0), e.get('end_frame', len(ref['joint_pos']))
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(ref['joint_pos']) or float(ref['fps']) != 50:
            raise ValueError(f"Invalid crop or frame rate: {e['name']}")
        rows.append(dict(name=e['name'], skill=skill_of(e['name']), start_frame=lo, end_frame=hi,
                         source_sha256=meta['source_sha256'], reference_sha256=sha256(bundle/'reference.npz'),
                         skeleton_sha256=sha256(bundle/'skeletons.npz'), gmr_model_sha256=meta['gmr_model_sha256'],
                         gmr_config_sha256=meta['gmr_config_sha256'], deployment_info_sha256=meta['deployment_info_sha256']))
    for key in ('name', 'source_sha256', 'reference_sha256'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate motion identity: {key}')
    return rows


def disjoint(train, heldout):
    for key in ('name', 'source_sha256', 'reference_sha256'):
        if {r[key] for r in train} & {r[key] for r in heldout}:
            raise ValueError(f'Training/held-out overlap: {key}')
    for key in ('gmr_model_sha256', 'gmr_config_sha256', 'deployment_info_sha256'):
        if len({r[key] for r in train + heldout}) != 1:
            raise ValueError(f'Mixed reference provenance: {key}')


def make_plan(args):
    old = read(args.original_plan)
    validate_plan(old)
    train = identities(args.train_manifest)
    training = {r['source_sha256'] for r in train}
    planned_train = {r['source_sha256'] for r in old['rows'] if r['split'] == 'train'}
    if not training <= planned_train:
        raise ValueError('Training manifest not drawn from original training split')
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    rows = [dict(r) for r in old['rows'] if r['split'] == 'heldout']
    used = {r['source_sha256'] for r in old['rows']} | training
    names = {r['name'] for r in old['rows']} | {r['name'] for r in train}
    candidates = []
    for path in sorted(args.raw_root.resolve().rglob('*')):
        if not path.is_file() or path.suffix.lower() != '.bvh' or not PATTERN.fullmatch(path.stem):
            continue
        name, digest = path.stem.lower(), sha256(path)
        if digest in used:
            continue
        if name in names:
            raise ValueError(f'Distinct source shares a name: {name}')
        used.add(digest)
        names.add(name)
        candidates.append(dict(name=name, skill=skill_of(name), split='heldout', seed=False,
                               source=str(path), source_sha256=digest, bundle=str(root/'bundles'/name),
                               audit=str(root/'audits'/name)))
    for skill in args.supplement_skills:
        rows.extend(ranked([r for r in candidates if r['skill'] == skill], args.seed)[:args.extra_per_skill])
    plan = dict(old, rows=rows, seed=args.seed)
    validate_plan(plan)
    if any(r['source_sha256'] in planned_train for r in rows):
        raise ValueError('Candidate overlaps original training pool')
    root.mkdir(parents=True)
    write(root/'plan.json', plan)
    write(root/'provenance.json', dict(original_plan_sha256=sha256(args.original_plan),
          plan_sha256=sha256(root/'plan.json'), train_manifest_sha256=sha256(args.train_manifest),
          train=train, excluded_training_sources=sorted(planned_train)))
    print(f'Planned {len(rows)} held-out candidates in {root}/plan.json; reuse original held-out bundles/audits.')


def select_heldout(rows):
    selected, missing = [], []
    for skill in SKILLS:
        eligible = [r for r in rows if r['skill'] == skill and r['status'] == 'candidate']
        eligible.sort(key=lambda r: (-r['quality']['proposed_crop']['frames'],
                                     -r['quality']['proposed_crop']['candidate_support'], r['name']))
        if eligible:
            selected.append(eligible[0])
        else:
            missing.append(skill)
    return selected, missing


def long_manifest(source, dest, horizon):
    source, dest = Path(source), Path(dest)
    rows = identities(source)
    spec = read(source)
    entries, excluded = [], []
    for e, r in zip(spec['motions'], rows):
        if r['end_frame']-r['start_frame'] < horizon+1:
            excluded.append(r['name'])
            continue
        entries.append(dict(name=r['name'], path=relative(source.parent/e['path'], dest.parent),
                            start_frame=r['start_frame'], end_frame=r['end_frame']))
    if entries:
        write(dest, dict(format=MANIFEST, motions=entries))
    return excluded


def curate(args):
    plan = read(args.plan)
    validate_plan(plan)
    provenance = read(args.plan.parent/'provenance.json')
    if sha256(args.plan) != provenance['plan_sha256']:
        raise ValueError('Held-out plan changed after planning')
    train = identities(args.train_manifest)
    if train != provenance['train'] or sha256(args.train_manifest) != provenance['train_manifest_sha256']:
        raise ValueError('Training manifest or reference changed after planning')
    if any(r['split'] != 'heldout' or r['seed'] or r['source_sha256'] in provenance['excluded_training_sources'] for r in plan['rows']):
        raise ValueError('Candidate not source-disjoint')
    settings = SimpleNamespace(plan=args.plan, min_frames=221, episode_steps=200, min_joint_activity=.05)
    rows = [review_row(r, plan, settings) for r in plan['rows']]
    if len({r['mujoco_version'] for r in rows}) != 1:
        raise ValueError('Mixed audit versions')
    selected, missing = select_heldout(rows)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema=SCHEMA, train_manifest=relative(args.train_manifest, out), train_manifest_sha256=sha256(args.train_manifest),
                  train=train, plan_sha256=sha256(args.plan), missing_skills=missing, candidates=rows, suites={})
    def add(name, path, horizon, excluded=()):
        report['suites'][name] = dict(manifest=path.name, manifest_sha256=sha256(path), episode_steps=horizon,
                                     clips=identities(path), excluded=list(excluded))
    held = out/'library_heldout.json'
    if selected and (not missing or args.allow_partial):
        write(held, manifest_for(selected, held))
        disjoint(train, identities(held))
        add('heldout', held, 200)
    for name, source in [('long_train', args.train_manifest), ('long_heldout', held)]:
        if source.exists():
            path = out/f'library_{name}.json'
            excluded = long_manifest(source, path, args.long_steps)
            if path.exists():
                add(name, path, args.long_steps, excluded)
    report['status'] = 'review_required' if 'heldout' in report['suites'] else 'heldout_quota_blocked'
    write(out/'suite.json', report)
    print(f"{report['status']}; missing skills: {missing}; suites: {list(report['suites'])}; see {out}/suite.json")


def validate_suite(report_path, manifest, checkpoint, horizon):
    """Validate just before launching the evaluator; all paths portable relative to suite."""
    report_path, manifest = Path(report_path), Path(manifest).resolve()
    report = read(report_path)
    if report.get('schema') != SCHEMA:
        raise ValueError('Unknown evaluation suite')
    train_path = report_path.parent/report['train_manifest']
    train = identities(train_path)
    if train != report['train'] or sha256(train_path) != report['train_manifest_sha256']:
        raise ValueError('Training manifest changed')
    old = read(Path(checkpoint).parent/'contract.json')
    if old.get('schema') != 'humanoidil_g1_multi_tracking_v1' or old.get('episode_steps') != 200:
        raise ValueError('Expected original 200-step multi-motion checkpoint')
    keys = ('name', 'start_frame', 'end_frame', 'reference_sha256', 'skeleton_sha256', 'gmr_model_sha256')
    def comparable(rows):
        return [{k:r[k] for k in keys} for r in rows]
    if comparable(old['clips']) != comparable(train):
        raise ValueError('Checkpoint training contract differs from suite training library')
    matches = [(n,s) for n,s in report['suites'].items() if (report_path.parent/s['manifest']).resolve() == manifest]
    if len(matches) != 1:
        raise ValueError('Manifest not registered in suite')
    name, spec = matches[0]
    rows = identities(manifest)
    if spec['episode_steps'] != horizon or sha256(manifest) != spec['manifest_sha256'] or rows != spec['clips']:
        raise ValueError('Evaluation suite horizon, manifest or reference changed')
    if any(r['end_frame']-r['start_frame'] < horizon+1 for r in rows):
        raise ValueError('Insufficient contiguous frames')
    if name in ('heldout', 'long_heldout'):
        disjoint(train, rows)
    elif name == 'long_train':
        if not all(r in train for r in rows):
            raise ValueError('Long training subset changed crop or identity')
    else:
        raise ValueError('Unknown suite name')
    return dict(suite=name, report_sha256=sha256(report_path), manifest_sha256=sha256(manifest),
                training_horizon=200, evaluation_horizon=horizon, missing_heldout_skills=report['missing_skills'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    a = subs.add_parser('plan')
    a.add_argument('--original-plan', type=Path, required=True)
    a.add_argument('--train-manifest', type=Path, required=True)
    a.add_argument('--raw-root', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--seed', type=int, default=42)
    a.add_argument('--supplement-skills', nargs='+', choices=SKILLS, default=['walk'])
    a.add_argument('--extra-per-skill', type=int, default=4)
    b = subs.add_parser('curate')
    b.add_argument('--plan', type=Path, required=True)
    b.add_argument('--train-manifest', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    b.add_argument('--long-steps', type=int, default=500)
    b.add_argument('--allow-partial', action='store_true', help='Explicitly allow missing held-out skills; report them')
    args = p.parse_args()
    if args.command == 'plan':
        if args.extra_per_skill < 0 or len(set(args.supplement_skills)) != len(args.supplement_skills):
            p.error('Invalid supplemental candidate configuration')
        make_plan(args)
    else:
        if args.long_steps <= 200:
            p.error('Long horizon must exceed 200 steps')
        curate(args)


if __name__ == '__main__':
    main()

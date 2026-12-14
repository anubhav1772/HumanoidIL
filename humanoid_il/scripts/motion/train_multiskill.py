"""Validated multi-skill launcher and skill-level evaluation summaries.

Delegates all physics, PPO, checkpoints and video logging to train_multi_tracking.
"""
import argparse
import json
import sys
from pathlib import Path

from humanoid_il.motion.reference import sha256
from humanoid_il.scripts.motion.batch_retarget import MANIFEST, read, write


def validated_manifest(review_path, split):
    report = read(review_path)
    if report.get('schema') != 'humanoidil_multiskill_review_v1':
        raise ValueError('Expected multi-skill curation report')
    if split not in report['manifests']:
        raise ValueError(f'{split} manifest unavailable: review candidate shortages')
    rows = {r['name']: r for r in report['clips']}
    if len(rows) != len(report['clips']):
        raise ValueError('Duplicate review names')
    names = report['selected']
    selected = [rows[n] for s in ('train','heldout') for n in names[s]]
    if len({r['source_sha256'] for r in selected}) != len(selected):
        raise ValueError('Train/held-out source overlap or duplicates')
    manifest_info = report['manifests'][split]
    manifest = Path(review_path).parent/manifest_info['file']
    if sha256(manifest) != manifest_info['sha256']:
        raise ValueError('Manifest changed after curation')
    spec = read(manifest)
    if spec['format'] != MANIFEST or [e['name'] for e in spec['motions']] != names[split]:
        raise ValueError('Manifest selection differs from curation')
    quota = report['clips_per_skill'] if split == 'train' else report['heldout_per_skill']
    counts = {s: 0 for s in report['skills']}
    for entry in spec['motions']:
        row = rows[entry['name']]
        c = row['quality']['proposed_crop']
        if row['split'] != split or row['status'] != 'candidate' or (entry['start_frame'],entry['end_frame']) != (c['start_frame'],c['end_frame']):
            raise ValueError('Manifest contains unreviewed crop or incorrect split')
        if entry['end_frame']-entry['start_frame'] <= report['episode_steps']:
            raise ValueError('Crop too short for configured horizon')
        counts[row['skill']] += 1
        bundle = (manifest.parent/entry['path']).resolve()
        if sha256(bundle/'reference.npz') != row['reference_sha256'] or sha256(bundle/'skeletons.npz') != row['skeleton_sha256']:
            raise ValueError(f"{entry['name']}: reference or skeleton changed after curation")
        if read(bundle/'metadata.json')['source_sha256'] != row['source_sha256']:
            raise ValueError('Source provenance changed')
    if any(n != quota for n in counts.values()):
        raise ValueError('Manifest is not balanced by skill')
    return manifest, report, rows


def summarize(run, names_to_skills):
    if run.get('status') != 'complete' or run.get('stage') != 'balanced physical evaluation':
        raise ValueError('Expected completed balanced evaluation run.json')
    motion_rows = run['per_motion']
    if len(motion_rows) != len(names_to_skills) or {r['name'] for r in motion_rows} != set(names_to_skills):
        raise ValueError('Evaluation motions differ from selected manifest')
    groups = {}
    for row in motion_rows:
        skill = names_to_skills[row['name']]
        groups.setdefault(skill, []).append(row)
    result = []
    for skill, rows in groups.items():
        episodes = sum(r['episodes'] for r in rows)
        completed = sum(r['completed'] for r in rows)
        failed = sum(r['failed'] for r in rows)
        incomplete = sum(r['incomplete'] for r in rows)
        if completed+failed+incomplete != episodes or episodes <= 0:
            raise ValueError('Invalid episode accounting')
        weights = [r['episodes']*r['mean_steps'] for r in rows]
        total = sum(weights)
        keys = set(rows[0]['mean_step_metrics'])
        if total <= 0 or any(set(r['mean_step_metrics']) != keys for r in rows):
            raise ValueError('Invalid transition metrics')
        metrics = {k: sum(w*r['mean_step_metrics'][k] for w,r in zip(weights,rows))/total for k in sorted(keys)}
        result.append(dict(skill=skill, motions=[r['name'] for r in rows], episodes=episodes, completed=completed,
                           failed=failed, incomplete=incomplete, completion_rate=completed/episodes,
                           mean_steps=total/episodes, mean_step_metrics=metrics))
    return dict(status='complete', checkpoint=run.get('evaluated_checkpoint'), mode=run['mode'], per_skill=result,
                macro_skill_completion_rate=sum(r['completion_rate'] for r in result)/len(result))


def launch(args, forwarded):
    manifest, report, _ = validated_manifest(args.review, args.split)
    if args.mode == 'train' and (args.split != 'train' or not args.approve):
        raise ValueError('Training requires train split and explicit --approve after reviewing crops')
    blocked = {'--manifest','--mode','--episode-steps','--split','--review','--approve'}
    if any(x == '--' or (x.startswith('--') and any(k.startswith(x.split('=',1)[0]) for k in blocked)) for x in forwarded):
        raise ValueError('Do not override validated manifest, mode or episode horizon')
    if args.split == 'heldout' and args.mode == 'eval' and '--transfer-eval' not in forwarded:
        forwarded += ['--transfer-eval']
    # Same interpreter and actual validated trainer; keep Isaac imports after AppLauncher.
    from humanoid_il.scripts.motion.train_multi_tracking import main as trainer
    sys.argv = [sys.argv[0], '--manifest', str(manifest), '--mode', args.mode, '--episode-steps', str(report['episode_steps']), *forwarded]
    print(f'[multi-skill] {args.mode} {args.split}: {report["selected"][args.split]}', flush=True)
    trainer()


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--review', required=True, type=Path)
    p.add_argument('--split', choices=('train','heldout'), default='train')
    p.add_argument('--mode', choices=('train','eval','pd','summarize'), default='train')
    p.add_argument('--approve', action='store_true')
    p.add_argument('--evaluation-run', type=Path, help='run.json for summarize mode')
    p.add_argument('--summary-output', type=Path, help='New skill-level summary JSON')
    args, forwarded = p.parse_known_args()
    if forwarded and forwarded[0] == '--':
        forwarded = forwarded[1:]
    if args.mode != 'summarize':
        if args.evaluation_run or args.summary_output:
            p.error('Summary options require summarize mode')
        launch(args, forwarded)
        return
    if forwarded or not args.evaluation_run or not args.summary_output:
        p.error('Summarize requires --evaluation-run and --summary-output only')
    manifest, report, rows = validated_manifest(args.review, args.split)
    expected = {e['name']: e for e in read(manifest)['motions']}
    library = read(args.evaluation_run.parent/'library.json')
    if library['episode_steps'] != report['episode_steps'] or len(library['clips']) != len(expected):
        raise ValueError('Evaluation library does not match reviewed horizon or size')
    for clip in library['clips']:
        name = clip['name']
        e = expected[name]
        r = rows[name]
        if any(clip[k] != e[k] for k in ('start_frame','end_frame')) or any(clip[k] != r[k] for k in ('reference_sha256','skeleton_sha256')):
            raise ValueError('Evaluation library provenance mismatch')
    result = summarize(read(args.evaluation_run), {name: rows[name]['skill'] for name in expected})
    result.update(split=args.split, manifest_sha256=sha256(manifest))
    write(args.summary_output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

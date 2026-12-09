"""Non-destructive preparation of expert-only, time-major NPZ demonstrations."""
import base64
import hashlib
import io
import html
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from humanoid_il.dataset.statistics import RunningMoments

SPLITS = ('train', 'validation', 'test')
FIELDS = ('episode_id', 'episode_step', 'env_id', 'reward', 'done', 'timeout')
DTYPES = {'episode_id': np.int64, 'episode_step': np.int64, 'env_id': np.int64, 'reward': np.float32, 'done': np.bool_, 'timeout': np.bool_, 'source_row': np.int64}
COMPATIBILITY = ('task', 'obs_dim', 'action_dim', 'history_length', 'policy_dt', 'checkpoint_sha256', 'observation_joint_names', 'action_joint_names', 'action_scale')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(path.read_text())


def load_manifest(path, metadata, approve=(), reason=None):
    """Validate v2 report manifest; only train exclusions can be approved."""
    manifest = read_json(path)
    if set(manifest.get('splits', {})) != set(SPLITS):
        raise ValueError('Manifest must describe train, validation and test')
    if approve and (not reason or not reason.strip()):
        raise ValueError('An explicit reason is required to approve exclusions')
    for split in SPLITS:
        entry, meta = manifest['splits'][split], metadata[split]
        for key in ('run_id', 'checkpoint_sha256'):
            if entry[key] != meta[key]:
                raise ValueError(f'{split}: manifest {key} mismatch')
        limit = entry['action_limit']
        if not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
            raise ValueError(f'{split}: invalid action limit')
        existing = entry.get('approved_exclusions', [])
        if not isinstance(existing, list) or any(not isinstance(e, dict) or type(e.get('episode_id')) is not int or not isinstance(e.get('reason'), str) or not e['reason'].strip() for e in existing):
            raise ValueError('Approved exclusions must be objects with episode_id and nonempty reason')
        candidates = set(entry['candidate_episode_ids'])
        if split != 'train' and existing:
            raise ValueError('Validation/test exclusions are forbidden in this baseline')
        if split == 'train':
            known = {e['episode_id'] for e in existing}
            existing = existing + [{'episode_id': i, 'reason': reason.strip()} for i in approve if i not in known]
        ids = [e['episode_id'] for e in existing]
        if len(set(ids)) != len(ids) or not set(ids) <= candidates:
            raise ValueError(f'{split}: duplicate or unreviewed exclusion')
        entry['approved_exclusions'] = existing
    manifest['status'] = 'approved_for_preprocessing'
    return manifest


def shard_files(path, meta):
    files = sorted(path.glob('shard_*.npz'))
    if meta['status'] != 'complete' or not files or len(files) != meta['shards']:
        raise ValueError(f'{path}: incomplete dataset or invalid shard count')
    if meta['transitions'] != meta['num_envs'] * meta['completed_steps']:
        raise ValueError(f'{path}: inconsistent transition count')
    if any(p.name != f'shard_{i:06d}.npz' for i, p in enumerate(files)):
        raise ValueError(f'{path}: noncontiguous shard numbering')
    return files


def fingerprint(files):
    return [{'name': p.name, 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in files]


def preflight(path, meta, entry):
    """First pass: exact episode counts, integrity of IDs and raw action threshold."""
    files = shard_files(path, meta)
    snapshot = fingerprint(files)
    exclude = {e['episode_id'] for e in entry['approved_exclusions']}
    n, a = meta['num_envs'], meta['action_dim']
    expected_id, expected_step = np.arange(n), np.zeros(n, dtype=np.int64)
    removed, flagged = Counter(), Counter()
    failed_ids, closed_ids = set(), set()
    total = done_count = timeout_count = 0
    for file in files:
        with np.load(file, allow_pickle=False) as z:
            act, executed = z['expert_action'], z['executed_action']
            m = len(act)
            if not m or m % n or act.shape != (m, a) or act.dtype != np.float32 or not np.isfinite(act).all():
                raise ValueError(f'{file}: invalid actions')
            if not np.array_equal(act, executed) or z['teacher_control'].shape != (m,) or not z['teacher_control'].all():
                raise ValueError(f'{file}: expected expert-only controls')
            data = {k: z[k] for k in FIELDS}
            if any(v.shape != (m,) or v.dtype != DTYPES[k] or not np.isfinite(v).all() for k, v in data.items()):
                raise ValueError(f'{file}: invalid trajectory fields')
            ids, steps, env, done, timeout = (data[k].reshape(-1, n) for k in ('episode_id', 'episode_step', 'env_id', 'done', 'timeout'))
            for t in range(len(ids)):
                if not np.array_equal(env[t], np.arange(n)) or not np.array_equal(ids[t], expected_id) or not np.array_equal(steps[t], expected_step) or np.any(timeout[t] & ~done[t]):
                    raise ValueError(f'{file}: episode continuity mismatch')
                closed_ids.update(map(int, ids[t][done[t]]))
                failed_ids.update(map(int, ids[t][done[t] & ~timeout[t]]))
                expected_id += n * done[t]
                expected_step = np.where(done[t], 0, expected_step + 1)
            flat_ids = data['episode_id']
            removed.update(map(int, flat_ids[np.isin(flat_ids, list(exclude))]))
            flagged.update(map(int, flat_ids[np.any(np.abs(act) > entry['action_limit'], axis=1)]))
            total += m
            done_count += int(done.sum())
            timeout_count += int(timeout.sum())
    if (total, done_count, timeout_count) != tuple(meta[k] for k in ('transitions', 'done_count', 'timeout_count')):
        raise ValueError(f'{path}: metadata counts mismatch')
    if set(removed) != exclude or not exclude <= closed_ids:
        raise ValueError(f'{path}: approved episode missing or not closed')
    if set(flagged) - exclude:
        raise ValueError(f'{path}: retained raw action exceedances in episodes {sorted(set(flagged) - exclude)}')
    if flagged != Counter({int(k): int(v) for k, v in entry['affected_episode_counts'].items()}) or failed_ids != set(entry['non_timeout_episode_ids']):
        raise ValueError(f'{path}: audit does not match manifest; regenerate report')
    if fingerprint(files) != snapshot:
        raise ValueError(f'{path}: source changed during scan')
    retained = total - sum(removed.values())
    if retained <= 0:
        raise ValueError(f'{path}: no retained rows')
    return dict(files=files, fingerprint=snapshot, retained=retained, removed=dict(removed), flagged=dict(flagged), removed_closed=len(exclude), removed_failed=len(exclude & failed_ids))


def combined(a, b):
    """Merge disjoint retained/excluded population moments without rereading rows."""
    if not b.n:
        return a.result()
    out = RunningMoments(len(a.mean))
    out.n = a.n + b.n
    delta = b.mean - a.mean
    out.mean = a.mean + delta * b.n / out.n
    out.m2 = a.m2 + b.m2 + delta**2 * a.n * b.n / out.n
    out.minimum = np.minimum(a.minimum, b.minimum)
    out.maximum = np.maximum(a.maximum, b.maximum)
    return out.result()


def export_split(source, target, meta, entry, plan, batch_rows=4096):
    target.mkdir()
    d, a, count = meta['obs_dim'], meta['action_dim'], plan['retained']
    arrays = {'observations': open_memmap(target/'observations.npy', mode='w+', dtype=np.float32, shape=(count, d)), 'expert_actions': open_memmap(target/'expert_actions.npy', mode='w+', dtype=np.float32, shape=(count, a))}
    arrays.update({k: open_memmap(target/f'{k}.npy', mode='w+', dtype=v, shape=(count,)) for k, v in DTYPES.items()})
    kept_obs, dropped_obs = RunningMoments(d), RunningMoments(d)
    kept_act, dropped_act = RunningMoments(a), RunningMoments(a)
    exclude = list(plan['removed'])
    offset = cursor = 0
    retained_done = retained_timeout = 0
    for file in plan['files']:
        with np.load(file, allow_pickle=False) as z:
            obs, act = z['observation'], z['expert_action']
            fields = {k: z[k] for k in FIELDS}
            m = len(act)
            if obs.shape != (m, d) or obs.dtype != np.float32 or act.shape != (m, a):
                raise ValueError(f'{file}: observation/action shape or dtype mismatch')
            for start in range(0, m, batch_rows):
                stop = min(start+batch_rows, m)
                sl = slice(start, stop)
                keep = ~np.isin(fields['episode_id'][sl], exclude)
                x, y = obs[sl], act[sl]
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(f'{file}: nonfinite observations or actions')
                if np.any(np.abs(y[keep]) > entry['action_limit']):
                    raise ValueError(f'{file}: retained action-limit exceedance')
                kept_obs.update(x[keep]); kept_act.update(y[keep])
                dropped_obs.update(x[~keep]); dropped_act.update(y[~keep])
                end = cursor + int(keep.sum())
                arrays['observations'][cursor:end] = x[keep]
                arrays['expert_actions'][cursor:end] = y[keep]
                for k in FIELDS:
                    arrays[k][cursor:end] = fields[k][sl][keep]
                arrays['source_row'][cursor:end] = np.arange(offset+start, offset+stop, dtype=np.int64)[keep]
                retained_done += int(fields['done'][sl][keep].sum())
                retained_timeout += int(fields['timeout'][sl][keep].sum())
                cursor = end
            offset += m
        print(f'{source.name}: exported {cursor:,}/{count:,} retained rows ({file.name})', flush=True)
    if cursor != count or offset != meta['transitions'] or retained_done != meta['done_count'] - plan['removed_closed'] or retained_done-retained_timeout != meta['done_count']-meta['timeout_count']-plan['removed_failed'] or fingerprint(plan['files']) != plan['fingerprint']:
        raise ValueError('Export count or source snapshot mismatch')
    for arr in arrays.values():
        arr.flush()
    arrays.clear()
    result = {'raw': {'observation': combined(kept_obs, dropped_obs), 'action': combined(kept_act, dropped_act)}, 'retained': {'observation': kept_obs.result(), 'action': kept_act.result()}}
    write_json(target/'statistics.json', result)
    write_json(target/'metadata.json', dict(format='humanoidil_bc_npy_v1', status='complete', split=source.name, source_metadata=meta, source_metadata_sha256=hashlib.sha256((source/'metadata.json').read_bytes()).hexdigest(), source_shards=plan['fingerprint'], transitions=count, removed_transitions=offset-count, removed_episode_counts=plan['removed'], approved_exclusions=entry['approved_exclusions'], action_limit=entry['action_limit'], done_count=retained_done, timeout_count=retained_timeout, source_row_definition='Zero-based global row in sorted source shards'))
    return result


def write_comparison(path, results, plans, metadata):
    """Standalone compact exact before/after report; no sampled statistics."""
    def table(headers, rows):
        cell = lambda v: html.escape(str(v))
        return '<table><tr>'+''.join(f'<th>{cell(v)}</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{cell(v)}</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    def maxabs(s):
        return np.maximum(np.abs(s['min']), np.abs(s['max']))
    rows = []
    for split, r in results.items():
        p = plans[split]
        rows.append([split, f"{metadata[split]['transitions']:,}", f"{sum(p['removed'].values()):,}", f"{p['retained']:,}", f"{maxabs(r['raw']['action']).max():.5g}", f"{maxabs(r['retained']['action']).max():.5g}"])
    parts = ['<h1>HumanoidIL | Preprocessing audit</h1><p>PASS: all retained labels satisfy the configured raw action bound; source trajectory continuity and export counts checked. This is not a physical tracking or safety assessment.</p>', table(['Split','Original','Excluded','Retained','Raw max |action|','Retained max |action|'], rows)]
    # Embed a log-scale comparison because rare divergent labels span several orders of magnitude.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    before, after = results['train']['raw']['action'], results['train']['retained']['action']
    joints = metadata['train']['action_joint_names']
    fig = Figure(figsize=(10, max(4, len(joints)*.28)), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    y = np.arange(len(joints))
    ax.scatter(np.maximum(maxabs(before), 1e-8), y, label='Raw', marker='o')
    ax.scatter(np.maximum(maxabs(after), 1e-8), y, label='Retained', marker='x')
    ax.set(xscale='log', yticks=y, yticklabels=[j.replace('_joint','') for j in joints], xlabel='Maximum absolute raw action (log scale; floor 1e-8)', title='Training action extrema before and after filtering')
    ax.invert_yaxis()
    ax.legend()
    ax.grid(axis='x', alpha=.25)
    image = io.BytesIO()
    fig.savefig(image, format='png', dpi=130)
    parts.append('<h2>Training action extrema</h2><img style="max-width:100%;height:auto" alt="Comparison of raw and retained action maxima by joint" src="data:image/png;base64,'+base64.b64encode(image.getvalue()).decode('ascii')+'">')
    for split,r in results.items():
        a,b = r['raw']['action'],r['retained']['action']
        parts.append(f'<h2>{split.title()} — exact action statistics</h2>')
        parts.append(table(['Joint','Raw std','Retained std','Raw max |a|','Retained max |a|'], [[j,f'{a["std"][i]:.5g}',f'{b["std"][i]:.5g}',f'{maxabs(a)[i]:.5g}',f'{maxabs(b)[i]:.5g}'] for i,j in enumerate(metadata[split]['action_joint_names'])]))
        a,b = r['raw']['observation'],r['retained']['observation']
        change = np.abs(np.asarray(a['std'])-b['std'])
        parts.append('<h3>Largest absolute input standard deviation changes</h3>'+table(['Flattened feature index','Raw std','Retained std','Absolute change'],[[int(i),f'{a["std"][i]:.5g}',f'{b["std"][i]:.5g}',f'{change[i]:.5g}'] for i in np.argsort(change)[-10:][::-1]]))
    parts.append('<h2>Limitations</h2><p>No clipping, subsampling or feature transformation applied. Exact moments only; no recomputed coverage histograms or temporal spectra. Validation/test remain unchanged. Stored policy features may be scaled and noisy. Normalization uses retained training rows only.</p>')
    path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Preprocessing audit</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#19384b}table{border-collapse:collapse;width:100%;margin-bottom:20px}th,td{padding:8px;border-bottom:1px solid #ccd8e0;text-align:left}th{background:#e5eef3}</style>'+''.join(parts)+'</html>')


def prepare(dataset_root, output, manifest_path, approve=(), reason=None, batch_rows=4096):
    dataset_root, output, manifest_path = map(Path, (dataset_root, output, manifest_path))
    if batch_rows < 1:
        raise ValueError('batch_rows must be positive')
    if output.exists() or output.resolve().is_relative_to(dataset_root.resolve()):
        raise ValueError('Output must be a new directory outside the raw dataset root')
    metadata = {s: read_json(dataset_root/s/'metadata.json') for s in SPLITS}
    for split, meta in metadata.items():
        if any(meta[k] != metadata['train'][k] for k in COMPATIBILITY):
            raise ValueError(f'{split}: incompatible source metadata')
    if len({m['run_id'] for m in metadata.values()}) != len(SPLITS):
        raise ValueError('Source run IDs must be distinct')
    manifest = load_manifest(manifest_path, metadata, approve, reason)
    plans = {s: preflight(dataset_root/s, metadata[s], manifest['splits'][s]) for s in SPLITS}
    output.parent.mkdir(parents=True, exist_ok=True)
    required = sum(plans[s]['retained']*(4*(metadata[s]['obs_dim']+metadata[s]['action_dim'])+sum(np.dtype(v).itemsize for v in DTYPES.values())) for s in SPLITS)
    if shutil.disk_usage(output.parent).free < required + 64*1024**2:
        raise OSError(f'Insufficient free space: need at least {(required+64*1024**2)/2**30:.2f} GiB')
    temp = Path(tempfile.mkdtemp(prefix=f'.{output.name}.', dir=output.parent))
    try:
        results = {s: export_split(dataset_root/s, temp/s, metadata[s], manifest['splits'][s], plans[s], batch_rows) for s in SPLITS}
        norm = results['train']['retained']['observation']
        np.savez(temp/'normalization.npz', mean=np.asarray(norm['mean'], dtype=np.float32), variance=np.asarray(norm['variance'], dtype=np.float32), count=np.int64(norm['count']))
        write_json(temp/'exclusion_manifest.json', manifest)
        write_comparison(temp/'report.html', results, plans, metadata)
        write_json(temp/'metadata.json', dict(format='humanoidil_bc_npy_v1', status='complete', splits={s: plans[s]['retained'] for s in SPLITS}, normalization_split='train', source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()))
        if output.exists():
            raise FileExistsError(output)
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return output

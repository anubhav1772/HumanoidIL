"""Capture synchronized physical states before auto-reset; no simulator imports."""
import json
from pathlib import Path

import numpy as np


def snapshot(env, i, state, target):
    def cpu(x):
        return x.detach().cpu().numpy().copy()
    result = {'frame': int(env.index[i].item())}
    for label, values in [('actual', state), ('reference', target)]:
        for key, value in values.items():
            x = value[i]
            if key in ('pos', 'bodies'):
                x = x - env.origins[i]
            result[f'{label}_{key}'] = cpu(x)
    return result


def transition_snapshot(env, i, state, target, raw, actions, commands, force, metrics):
    result = snapshot(env, i, state, target)
    def cpu(x):
        return x.detach().cpu().numpy().copy()
    result.update(raw_action=cpu(raw[i]), action=cpu(actions[i]), command=cpu(commands[i]),
                  foot_force_w=cpu(force[i, 0]), foot_force_peak=cpu(force[i].norm(dim=-1).amax(dim=0)),
                  **{k: float(v[i].item()) for k, v in metrics.items()})
    return result


def save_recording(output, env, frames, transitions, checkpoint):
    if len(frames) != len(transitions)+1 or not transitions:
        raise ValueError('Expected K+1 state samples and K transitions')
    state_keys = list(frames[0])
    arrays = {k: np.stack([f[k] for f in frames]) for k in state_keys}
    for k in transitions[0]:
        if k not in state_keys:
            arrays[k] = np.stack([f[k] for f in transitions])
    if not np.all(np.diff(arrays['frame']) == 1):
        raise ValueError('Nonconsecutive reference frames in recording')
    arrays.update(fps=np.array(1/env.step_dt), joint_names=np.asarray(env.names),
                  body_names=np.asarray(env.tracked_body_names), action_scale=np.array(env.scale))
    if any(a.dtype.kind in 'fci' and not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite recording')
    output = Path(output)
    np.savez_compressed(output/'tracking_rollout.npz', **arrays)
    meta = dict(schema='humanoidil_tracking_rollout_v1', checkpoint=str(checkpoint) if checkpoint else None,
                reference_sha256=env.reference_sha256, skeleton_sha256=env.skeleton_sha256,
                env_id=env.recorded_env_id, start_frame=int(arrays['frame'][0]), end_frame=int(arrays['frame'][-1]),
                steps=len(transitions), failed=bool(arrays['failed'][-1]), completed=bool(arrays['completed'][-1]),
                coordinate_frame='world axes, environment origin subtracted', quaternion='wxyz',
                foot_force='net link contact force (history index 0); peak is maximum norm over history; not ground-filtered')
    (output/'recording.json').write_text(json.dumps(meta, indent=2)+'\n')
    return meta

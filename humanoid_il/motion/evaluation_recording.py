"""Replay selected first-episode assignments with a frozen policy; no training."""
import json
import re
from pathlib import Path

import torch

from humanoid_il.motion.multi_tracking_training import recording_for_motion, stratified_assignments
from humanoid_il.motion.tracking_record import snapshot


def select_recordings(clips, episodes, horizon):
    """Nearest midpoint successful and failed episode, where available, per clip."""
    selected = []
    for clip in clips:
        midpoint = (clip['start_frame'] + clip['end_frame'] - horizon - 1) / 2
        rows = [r for r in episodes if r['motion_id'] == clip['id']]
        for outcome in ('completed', 'failed'):
            eligible = [r for r in rows if r[outcome]]
            if eligible:
                row = min(eligible, key=lambda r: (abs(r['start_frame'] - midpoint), r['start_frame'], r['env']))
                selected.append((clip, outcome, row))
    return selected


@torch.inference_mode()
def record_evaluation(env, policy, output, checkpoint, episodes_per_motion):
    """Replay selected benchmark assignments after metrics are finalized.

    Replays may differ from original outcomes; actual terminal status is recorded.
    Preserve the original robot index and full batch of starting assignments.
    """
    output = Path(output)
    episodes = json.loads((output/'episodes.json').read_text())
    ids, starts = stratified_assignments(env.library, episodes_per_motion)
    if len(episodes) != env.num_envs or len(ids) != env.num_envs:
        raise ValueError('Evaluation assignment count mismatch')
    for i, row in enumerate(episodes):
        if (row['env'], row['motion_id'], row['start_frame']) != (i, int(ids[i]), int(starts[i])):
            raise ValueError('Evaluation assignment mismatch')
    records = []
    initial_steps = env.physics_steps
    for clip, outcome, row in select_recordings(env.library.clips, episodes, env.max_episode_length):
        i = row['env']
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", clip['name'])
        dest = output/'rollouts'/f"{clip['id']:02d}_{safe_name}"/f'{outcome}_candidate'
        dest.mkdir(parents=True, exist_ok=False)
        env.reset(env.all_ids, start_frames=starts, motion_ids=ids)
        obs, _ = env.get_observations()
        env.record_env = env.recorded_env_id = i
        env.recorded_transition = None
        try:
            frames = [snapshot(env, i, env.state(), env.reference(env.index))]
            transitions = []
            for _ in range(env.max_episode_length):
                obs, _, done, extras = env.step(policy(obs))
                if int(extras['motion_ids'][i]) != clip['id']:
                    raise RuntimeError('Replay motion changed before termination')
                sample = env.recorded_transition
                if sample is None:
                    raise RuntimeError('Missing pre-reset recording')
                frames.append({k: sample[k] for k in frames[0]})
                transitions.append(sample)
                if bool(done[i]):
                    break
            if not bool(done[i]):
                raise RuntimeError('Replay did not terminate within evaluation horizon')
            meta = recording_for_motion(dest, env, frames, transitions, checkpoint, clip)
        finally:
            env.record_env = None
            env.recorded_env_id = None
        entry = dict(directory=str(dest.relative_to(output)), selection=outcome, original_episode=row,
                     replay_steps=meta['steps'], replay_completed=meta['completed'], replay_failed=meta['failed'])
        (dest/'selection.json').write_text(json.dumps(entry, indent=2)+'\n')
        records.append(entry)
        print(f"[evaluation recording] {clip['name']} {outcome} candidate: {meta['steps']} steps, completed={meta['completed']}", flush=True)
    report = dict(recordings=records, replay_physics_steps=env.physics_steps-initial_steps)
    (output/'recordings.json').write_text(json.dumps(report, indent=2)+'\n')
    return report

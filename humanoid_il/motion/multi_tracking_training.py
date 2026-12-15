"""Multi-motion training/evaluation helpers; no Isaac imports."""
import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from humanoid_il.motion.tracking import REWARD_SPECS, TRACK_BODIES
from humanoid_il.motion.tracking_record import snapshot, save_recording
from humanoid_il.motion.tracking_video import PeriodicVideoEnv


def contract_for(env, obs):
    return dict(schema='humanoidil_g1_multi_tracking_v1', clips=env.library.clips,
                episode_steps=env.max_episode_length, action_scale=env.scale, physics_dt=env.physics_dt,
                decimation=env.decimation, joint_names=list(env.names), body_names=list(TRACK_BODIES),
                observation_dim=obs.shape[1], action_dim=env.num_actions,
                reward_specs={k: list(v) for k, v in REWARD_SPECS.items()})


def validate_warm_start(checkpoint, contract, cfg, *, allow_horizon_change=False):
    """Change reference distribution, never silently change observation/control semantics."""
    parent = Path(checkpoint).parent
    old = json.loads((parent/'contract.json').read_text())
    prior = json.loads((parent/'config.json').read_text())['ppo']
    if old.get('schema') not in ('humanoidil_g1_tracking_v1', 'humanoidil_g1_multi_tracking_v1'):
        raise ValueError('Unknown source tracking contract')
    for key in ('episode_steps', 'action_scale', 'physics_dt', 'decimation', 'joint_names', 'body_names',
                'observation_dim', 'action_dim', 'reward_specs'):
        if key == 'episode_steps' and allow_horizon_change:
            if key not in old or not 0 < old[key] < contract[key]:
                raise ValueError('Long-horizon evaluation requires a strictly longer horizon')
            continue
        if key not in old or old[key] != contract[key]:
            raise ValueError(f'Warm-start contract mismatch: {key}')
    for key in ('policy', 'empirical_normalization'):
        if prior.get(key) != cfg[key]:
            raise ValueError(f'Warm-start network configuration mismatch: {key}')
    if cfg['empirical_normalization']:
        raise ValueError('Warm-start expects unnormalized observations')


def warm_start_runner(runner, checkpoint):
    runner.load(str(checkpoint), load_optimizer=False)
    source_iteration = int(runner.current_learning_iteration)
    runner.current_learning_iteration = 0
    # Runner was newly constructed: Adam state and adaptive LR remain fresh.
    return dict(warm_start_checkpoint=str(Path(checkpoint).resolve()), source_iteration=source_iteration)


class MotionStats:
    """Accumulate transition-weighted errors and episode outcomes on GPU for one rollout."""
    def __init__(self, library):
        self.library = library
        self.n = library.num_motions
        self.device = library.device
        self.clear()

    def clear(self):
        self.count = torch.zeros(self.n, device=self.device)
        self.sums = {}

    def add(self, extras):
        ids = extras['motion_ids']  # PRE-reset IDs
        self.count.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
        for k, v in extras['metrics'].items():
            if k not in self.sums:
                self.sums[k] = torch.zeros_like(self.count)
            self.sums[k].scatter_add_(0, ids, v.detach().float())

    def report(self):
        counts = self.count.cpu().tolist()
        sums = {k: v.cpu().tolist() for k, v in self.sums.items()}
        result = {}
        for i, clip in enumerate(self.library.clips):
            prefix = f"Motion/{clip['name']}"
            n = counts[i]
            result[f'{prefix}/transitions'] = int(n)
            if not n:
                continue
            completed, failed = sums['completed'][i], sums['failed'][i]
            result[f'{prefix}/completed'] = int(completed)
            result[f'{prefix}/failed'] = int(failed)
            if completed + failed:
                result[f'{prefix}/completion_rate'] = completed/(completed+failed)
            for key, values in sums.items():
                if key not in ('completed', 'failed'):
                    result[f'{prefix}/{key}'] = values[i]/n
        self.clear()
        return result


class StatsEnv:
    """Wrap the PPO-facing environment, after evaluation robot slicing."""
    def __init__(self, env):
        self.env = env
        self.stats = MotionStats(env.library)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        obs, rewards, done, extras = self.env.step(actions)
        self.stats.add(extras)
        return obs, rewards, done, extras

    def evaluate(self):
        return self.stats.report()


def video_assignment(clips, completed, interval, horizon, seed, random_start=False):
    # Exact multiples cycle 0..N-1; optional final nonmultiple uses next slot.
    slot = (completed + interval - 1)//interval - 1
    clip = clips[slot % len(clips)]
    lo, hi = clip['start_frame'], clip['end_frame']-horizon-1
    start = random.Random(seed+completed).randint(lo, hi) if random_start else (lo+hi)//2
    return clip, start


def recording_for_motion(output, env, frames, transitions, checkpoint, clip):
    # Capture identity at episode start; base may have switched motion at terminal reset.
    proxy = SimpleNamespace(step_dt=env.step_dt, names=env.names, tracked_body_names=env.tracked_body_names,
                            scale=env.scale, reference_sha256=clip['reference_sha256'], skeleton_sha256=clip['skeleton_sha256'],
                            recorded_env_id=env.recorded_env_id)
    meta = save_recording(output, proxy, frames, transitions, checkpoint)
    meta.update(motion_id=clip['id'], motion_name=clip['name'], motion_crop=[clip['start_frame'], clip['end_frame']])
    (Path(output)/'recording.json').write_text(json.dumps(meta, indent=2)+'\n')
    return meta


class MultiPeriodicVideoEnv(PeriodicVideoEnv):
    """One frozen deterministic eval robot; not included in any PPO metrics or buffer."""
    def _slice(self, obs, extras):
        obs, extras = super()._slice(obs, extras)
        for k in ('motion_ids', 'start_frames', 'frame_ids'):
            if k in extras:
                extras[k] = extras[k][:self.num_envs]
        for k in ('smoothness', 'smoothness_valid'):
            if k in extras:
                extras[k] = {name: value[:self.num_envs] for name, value in extras[k].items()}
        return obs, extras

    def start_video(self, runner, completed_iterations, checkpoint):
        if completed_iterations in self.scheduled:
            return
        if self.actor is not None or runner.empirical_normalization:
            raise RuntimeError('Active evaluation or unsupported observation normalization')
        self.scheduled.add(completed_iterations)
        self.actor = copy.deepcopy(runner.alg.policy.actor).eval().requires_grad_(False)
        self.clip, start = video_assignment(self.library.clips, completed_iterations, self.args.video_interval,
                                            self.max_episode_length, self.args.seed, self.args.video_random_start)
        self.out = Path(self.args.output)/'videos'/f'iter_{completed_iterations:06d}'
        self.out.mkdir(parents=True, exist_ok=False)
        self.checkpoint, self.iteration = checkpoint, completed_iterations
        ids = torch.tensor([self.eval_id], device=self.device)
        with torch.inference_mode():
            self.base.reset(ids, start_frames=torch.full_like(ids, start), motion_ids=torch.full_like(ids, self.clip['id']))
            self._full_obs, _ = self.base.get_observations()
            self.base.record_env = self.base.recorded_env_id = self.eval_id
            self.frames = [snapshot(self.base, self.eval_id, self.base.state(), self.base.reference(self.base.index))]
        self.transitions = []
        print(f"[multi video] iteration {completed_iterations}: {self.clip['name']} frame {start}", flush=True)

    def step(self, actions):
        with torch.inference_mode():
            extra = (torch.zeros((1, self.num_actions), device=self.device, dtype=actions.dtype) if self.actor is None
                     else self.actor(self._full_obs[self.eval_id:self.eval_id+1]))
        obs, reward, done, extras = self.base.step(torch.cat((actions, extra), dim=0))
        self._full_obs = obs
        if self.actor is not None:
            sample = self.base.recorded_transition
            self.frames.append({k: sample[k] for k in self.frames[0]})
            self.transitions.append(sample)
            if bool(done[self.eval_id].item()):
                meta = recording_for_motion(self.out, self.base, self.frames, self.transitions, self.checkpoint, self.clip)
                self.pending.append((self.out, self.iteration, meta))
                self.base.record_env = None
                self.actor = None
        obs, extras = self._slice(obs, extras)
        return obs, reward[:self.num_envs], done[:self.num_envs], extras

    def render_pending(self, log_step):
        while self.pending:
            out, iteration, meta = self.pending.pop(0)
            video = out/'comparison.mp4'
            cmd = [sys.executable, '-m', 'humanoid_il.scripts.motion.visualize_tracking', '--rollout', str(out/'tracking_rollout.npz'),
                   '--model', str(self.args.video_model), '--output', str(out/'render'),
                   '--label', f"PPO {iteration} | {meta['motion_name']}", '--fps', str(self.args.video_fps), '--video-only']
            status = dict(iteration=iteration, motion_id=meta['motion_id'], motion_name=meta['motion_name'],
                          start_frame=meta['start_frame'], steps=meta['steps'], completed=meta['completed'])
            try:
                with (out/'render.log').open('w') as log:
                    subprocess.run(cmd, env=dict(os.environ, MUJOCO_GL=self.args.video_gl), stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=180)
                (out/'render'/'comparison.mp4').replace(video)
                status['render_status'] = 'complete'
                self.video_count += 1
                if self.wandb is not None:
                    try:
                        self.wandb.log({'Evaluation/video': self.wandb.Video(str(video), format='mp4'),
                                        'Evaluation/checkpoint_iteration': iteration, 'Evaluation/motion_id': meta['motion_id'],
                                        'Evaluation/motion_name': meta['motion_name'], 'Evaluation/start_frame': meta['start_frame'],
                                        'Evaluation/steps': meta['steps'], 'Evaluation/completed': int(meta['completed'])}, step=log_step)
                    except Exception as exc:
                        status['wandb_error'] = str(exc)
                        print(f'[multi video] W&B upload failed: {exc}', flush=True)
            except (OSError, subprocess.SubprocessError) as exc:
                self.render_failures += 1
                status.update(render_status='failed', error=str(exc))
                print(f'[multi video] render failed; trajectory retained: {out}', flush=True)
            (out/'video_status.json').write_text(json.dumps(status, indent=2)+'\n')


def stratified_assignments(library, episodes_per_motion):
    ids = torch.arange(library.num_motions, device=library.device).repeat_interleave(episodes_per_motion)
    starts = torch.cat([torch.linspace(c['start_frame'], c['end_frame']-library.episode_steps-1,
                                       episodes_per_motion, device=library.device).round().long() if episodes_per_motion > 1
                        else torch.tensor([(c['start_frame']+c['end_frame']-library.episode_steps-1)//2], device=library.device)
                        for c in library.clips])
    return ids, starts


def evaluate_balanced(env, policy, output, episodes_per_motion):
    """Exactly one first episode per robot, with fixed stratified starts per motion."""
    ids, starts = stratified_assignments(env.library, episodes_per_motion)
    if len(ids) != env.num_envs:
        raise ValueError('Evaluation requires num_motions * episodes_per_motion robots')
    env.reset(env.all_ids, start_frames=starts, motion_ids=ids)
    obs, _ = env.get_observations()
    active = torch.ones_like(ids, dtype=torch.bool)
    counts = torch.zeros_like(ids)
    completed, failed = torch.zeros_like(active), torch.zeros_like(active)
    sums = {}
    smoothness = None
    with torch.inference_mode():
        for _ in range(env.max_episode_length):
            action = policy(obs) if policy is not None else torch.zeros(env.num_envs, env.num_actions, device=env.device)
            obs, _, done, extras = env.step(action)
            if not torch.equal(extras['motion_ids'][active], ids[active]):
                raise RuntimeError('First episode motion changed unexpectedly')
            metrics = extras['metrics']
            if 'smoothness' in extras:
                from humanoid_il.motion.smoothness import SmoothnessStats
                if smoothness is None:
                    smoothness = SmoothnessStats(env.library)
                smoothness.add(extras, active)
            counts += active.long()
            completed |= active & metrics['completed'].bool()
            failed |= active & metrics['failed'].bool()
            for k, v in metrics.items():
                if k not in ('failed', 'completed'):
                    sums.setdefault(k, torch.zeros_like(v)).add_(torch.where(active, v, 0.))
            active &= ~done.bool()
            if not active.any():
                break
    def summarize(mask):
        n = int(mask.sum().item())
        c, f = int(completed[mask].sum().item()), int(failed[mask].sum().item())
        denominator = counts[mask].sum().item()
        return dict(episodes=n, completed=c, failed=f, incomplete=n-c-f, completion_rate=c/n,
                    mean_steps=float(counts[mask].float().mean().item()),
                    mean_step_metrics={k: v[mask].sum().item()/denominator for k, v in sums.items()})
    per_motion = [dict(motion_id=c['id'], name=c['name'],
                       unique_start_frames=int(starts[ids == c['id']].unique().numel()),
                       **summarize(ids == c['id'])) for c in env.library.clips]
    result = dict(mode='ppo' if policy is not None else 'zero_residual_pd', **summarize(torch.ones_like(active)),
                  per_motion=per_motion, macro_completion_rate=sum(x['completion_rate'] for x in per_motion)/len(per_motion))
    episodes = [dict(env=i, motion_id=int(ids[i]), start_frame=int(starts[i]), steps=int(counts[i]),
                     completed=bool(completed[i]), failed=bool(failed[i]),
                     **{k: float(v[i]/counts[i]) for k, v in sums.items()}) for i in range(env.num_envs)]
    if smoothness is not None:
        result['smoothness'] = smoothness.report()
    (Path(output)/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (Path(output)/'episodes.json').write_text(json.dumps(episodes, indent=2, allow_nan=False)+'\n')
    return result

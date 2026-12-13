"""One isolated evaluation robot, stepped alongside PPO but excluded from its data."""
import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

from humanoid_il.motion.tracking_record import snapshot, save_recording


class PeriodicVideoEnv:
    def __init__(self, env, args, wandb_module=None):
        self.base = env
        self.num_envs = args.num_envs
        if env.num_envs != self.num_envs + 1:
            raise ValueError('Expected N training robots and one evaluation robot')
        self.eval_id = self.num_envs
        self.args = args
        self.wandb = wandb_module
        self.actor = None
        self.pending = []
        self.scheduled = set()
        self.video_count = 0
        self.render_failures = 0
        self._full_obs = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def episode_length_buf(self):
        return self.base.episode_length_buf[:self.num_envs]

    def _slice(self, obs, extras):
        extras = dict(extras)
        extras['observations'] = {k: v[:self.num_envs] for k, v in extras['observations'].items()}
        if 'metrics' in extras:
            extras['metrics'] = {k: v[:self.num_envs] for k, v in extras['metrics'].items()}
            extras['log'] = {f'Tracking/{k}': v.mean() for k, v in extras['metrics'].items()}
        if 'time_outs' in extras:
            extras['time_outs'] = extras['time_outs'][:self.num_envs]
        return obs[:self.num_envs], extras

    def get_observations(self):
        self._full_obs, extras = self.base.get_observations()
        return self._slice(self._full_obs, extras)

    def reset(self):
        self.base.reset()
        return self.get_observations()

    def start_video(self, runner, completed_iterations, checkpoint):
        if completed_iterations in self.scheduled:
            return
        if self.actor is not None:
            raise RuntimeError('Previous evaluation is still active; increase --video-interval')
        if runner.empirical_normalization:
            raise ValueError('Periodic video currently requires unnormalized actor observations')
        self.scheduled.add(completed_iterations)
        self.actor = copy.deepcopy(runner.alg.policy.actor).eval().requires_grad_(False)
        start = self.args.video_start_frame
        if start is None:
            start = random.Random(self.args.seed + completed_iterations).randint(self.base.start, self.base.end-self.base.max_episode_length-1)
        self.out = Path(self.args.output)/'videos'/f'iter_{completed_iterations:06d}'
        self.out.mkdir(parents=True, exist_ok=False)
        self.checkpoint = checkpoint
        self.iteration = completed_iterations
        ids = torch.tensor([self.eval_id], device=self.device)
        with torch.inference_mode():
            self.base.reset(ids, start_frames=torch.tensor([start], device=self.device))
            self._full_obs, _ = self.base.get_observations()
            self.base.record_env = self.base.recorded_env_id = self.eval_id
            self.frames = [snapshot(self.base, self.eval_id, self.base.state(), self.base.reference(self.base.index))]
        self.transitions = []
        print(f'[tracking video] iteration {completed_iterations}: evaluation env {self.eval_id}, reference frame {start}', flush=True)

    def step(self, actions):
        if self.actor is None:
            extra_action = torch.zeros((1, self.num_actions), device=self.device, dtype=actions.dtype)
        else:
            with torch.inference_mode():
                extra_action = self.actor(self._full_obs[self.eval_id:self.eval_id+1])
        obs, reward, done, extras = self.base.step(torch.cat((actions, extra_action), dim=0))
        self._full_obs = obs
        if self.actor is not None:
            sample = self.base.recorded_transition
            self.frames.append({k: sample[k] for k in self.frames[0]})
            self.transitions.append(sample)
            if bool(done[self.eval_id].item()):
                meta = save_recording(self.out, self.base, self.frames, self.transitions, self.checkpoint)
                self.pending.append((self.out, self.iteration, meta))
                self.base.record_env = None
                self.actor = None
        obs, extras = self._slice(obs, extras)
        return obs, reward[:self.num_envs], done[:self.num_envs], extras

    def render_pending(self, log_step):
        """Run outside the PPO rollout; GL context is isolated in a child process."""
        while self.pending:
            out, iteration, meta = self.pending.pop(0)
            video = out/'comparison.mp4'
            cmd = [sys.executable, '-m', 'humanoid_il.scripts.motion.visualize_tracking',
                   '--rollout', str(out/'tracking_rollout.npz'), '--model', str(self.args.video_model),
                   '--output', str(out/'render'), '--label', f'PPO iteration {iteration}',
                   '--fps', str(self.args.video_fps), '--video-only']
            child_env = dict(os.environ, MUJOCO_GL=self.args.video_gl)
            result = dict(iteration=iteration, start_frame=meta['start_frame'], steps=meta['steps'], completed=meta['completed'])
            try:
                with (out/'render.log').open('w') as log:
                    subprocess.run(cmd, env=child_env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
                (out/'render'/'comparison.mp4').replace(video)
                result['render_status'] = 'complete'
                self.video_count += 1
                if self.wandb is not None:
                    try:
                        self.wandb.log({'Evaluation/video': self.wandb.Video(str(video), format='mp4'),
                                        'Evaluation/checkpoint_iteration': iteration,
                                        'Evaluation/start_frame': meta['start_frame'], 'Evaluation/steps': meta['steps'],
                                        'Evaluation/completed': int(meta['completed'])}, step=log_step)
                    except Exception as exc:
                        result['wandb_error'] = str(exc)
                        print(f'[tracking video] W&B upload failed: {exc}', flush=True)
            except (OSError, subprocess.SubprocessError) as exc:
                self.render_failures += 1
                result.update(render_status='failed', error=str(exc))
                print(f'[tracking video] Rendering failed; rollout retained at {out}; see render.log', flush=True)
            (out/'video_status.json').write_text(json.dumps(result, indent=2)+'\n')

    def schedule(self, runner, iteration, final=False):
        completed = iteration + 1  # vendored runner stores zero-based iteration
        self.render_pending(iteration)
        if completed not in self.scheduled and (final or completed % self.args.video_interval == 0):
            checkpoint = Path(self.args.output)/f'model_{iteration}.pt'
            if not checkpoint.exists():
                runner.save(str(checkpoint))
            self.start_video(runner, completed, checkpoint)

    def finish(self, runner):
        # No training samples or optimizer updates after learn() returns.
        def drain():
            with torch.inference_mode():
                while self.actor is not None:
                    self.step(torch.zeros(self.num_envs, self.num_actions, device=self.device))
            self.render_pending(runner.current_learning_iteration)
        drain()
        self.schedule(runner, runner.current_learning_iteration, final=True)
        drain()

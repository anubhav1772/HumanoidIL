"""M3.1 smoke test, PD baseline, PPO training and deterministic policy evaluation."""
import argparse
import copy
import json
import math
import re
import sys
import traceback
from pathlib import Path
from datetime import datetime, timezone


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Training run parent directory; exact fresh directory for other modes')
    p.add_argument('--run-name', help='Optional training run suffix; default: env<N>_seed<S>')
    p.add_argument('--exact-output', action='store_true', help='Use --output directly for training (legacy behavior)')
    p.add_argument('--mode', choices=('smoke', 'pd', 'train', 'eval'), default='smoke')
    p.add_argument('--num-envs', '--num_envs', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--end-frame', type=int, help='Exclusive end index; no wrapping')
    p.add_argument('--episode-steps', type=int, default=200)
    p.add_argument('--random-start', action='store_true', help='Random rather than stratified eval starts')
    p.add_argument('--action-scale', type=float, default=.25, help='Residual scale in rad')
    p.add_argument('--iterations', type=int, default=500)
    p.add_argument('--logger', choices=('tensorboard', 'wandb'), default='tensorboard', help='Training metrics backend')
    p.add_argument('--wandb-project', default='HumanoidIL-MotionTracking', help='W&B project for training')
    p.add_argument('--smoke-steps', type=int, default=32)
    p.add_argument('--checkpoint', type=Path, help='Local trusted checkpoint from this task, eval mode only')
    p.add_argument('--resume', type=Path, help='Trusted local training checkpoint; --iterations counts additional iterations')
    p.add_argument('--record-env', type=int, help='Record first episode of this environment (pd/eval/smoke only)')
    p.add_argument('--video-interval', type=int, default=0, help='Record one deterministic eval episode every N completed PPO iterations; 0 disables')
    p.add_argument('--video-model', type=Path, default=Path('../GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    p.add_argument('--video-fps', type=int, default=25)
    p.add_argument('--video-gl', choices=('egl', 'osmesa', 'glfw'), default='egl')
    p.add_argument('--video-start-frame', type=int, help='Use a fixed reference start instead of a random one per checkpoint')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if min(args.num_envs, args.episode_steps, args.iterations, args.smoke_steps) < 1 or not math.isfinite(args.action_scale) or args.action_scale <= 0:
        p.error('Positive environment count, steps, iterations and action scale required')
    if not args.wandb_project.strip():
        p.error('--wandb-project must not be empty')
    if args.logger == 'wandb' and args.mode != 'train':
        p.error('--logger wandb is supported in train mode only')
    if args.start_frame < 0 or (args.end_frame is not None and args.end_frame <= args.start_frame):
        p.error('Invalid reference frame window')
    if (args.mode == 'eval') != (args.checkpoint is not None):
        p.error('--checkpoint is required for eval and only accepted in eval mode')
    if args.resume is not None and (args.mode != 'train' or not args.resume.is_file()):
        p.error('--resume requires train mode and an existing checkpoint')
    if args.record_env is not None and (args.mode == 'train' or not 0 <= args.record_env < args.num_envs):
        p.error('--record-env requires a valid environment index and a non-training mode')
    if args.video_interval < 0 or not 1 <= args.video_fps <= 50:
        p.error('Invalid video interval or fps')
    if args.video_interval and (args.mode != 'train' or not args.video_model.is_file()):
        p.error('--video-interval requires train mode and an existing --video-model')
    if args.video_interval and args.video_interval * 24 < args.episode_steps:
        p.error('Video interval must allow a full evaluation horizon (24 policy steps per iteration)')
    if args.video_start_frame is not None and not args.video_interval:
        p.error('--video-start-frame requires periodic video')
    if args.checkpoint and not args.checkpoint.is_file():
        p.error('Checkpoint does not exist')
    if not (args.motion/'reference.npz').is_file() or not (args.motion/'skeletons.npz').is_file():
        p.error('--motion must contain reference.npz and skeletons.npz')
    try:
        args.output = create_run_directory(args.output, args.mode, args.num_envs, args.seed, args.run_name, args.exact_output)
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))
    print(f'[tracking] Run directory: {args.output}', flush=True)
    # Match the repo's tested headless flow; no imports of assets or environments before AppLauncher.
    args.headless = True
    print('[tracking] Launching Isaac Sim', flush=True)
    launcher = AppLauncher(args)
    run = dict(status='running', stage='imports')
    try:
        import numpy as np
        import torch
        from isaaclab.utils.seed import configure_seed

        # Pin the interface to the existing vendored runner instead of Isaac's installed RSL-RL.
        vendored = Path(__file__).resolve().parents[3] / 'rsl_rl'
        if not (vendored/'rsl_rl'/'runners'/'on_policy_runner.py').is_file():
            raise RuntimeError('Missing vendored RSL-RL directory')
        sys.path.insert(0, str(vendored))
        import rsl_rl
        if not Path(rsl_rl.__file__).resolve().is_relative_to(vendored.resolve()):
            raise RuntimeError(f'Unexpected RSL-RL import: {rsl_rl.__file__}')
        from rsl_rl.runners import OnPolicyRunner
        from humanoid_il.envs.g1.g1_tracking_env import G1TrackingEnv
        from humanoid_il.motion.tracking import REWARD_SPECS, TRACK_BODIES, TrackingRunConfig, ppo_config

        wandb_module = None
        if args.logger == 'wandb':
            try:
                import wandb as wandb_module
            except ImportError as exc:
                raise RuntimeError('W&B logging requires wandb in the Isaac Lab Python environment') from exc

        configure_seed(args.seed)
        run['stage'] = 'scene initialization / RSI'
        print('[tracking] Creating scene and validating reference-state initialization', flush=True)
        scene_args = copy.copy(args)
        if args.video_interval:
            scene_args.num_envs += 1
        env = G1TrackingEnv(scene_args)
        if args.video_interval:
            from humanoid_il.motion.tracking_video import PeriodicVideoEnv
            if args.video_start_frame is not None and not env.start <= args.video_start_frame <= env.end-env.max_episode_length-1:
                raise ValueError('Video start frame is outside valid reference window')
            env.cfg.update(num_envs=args.num_envs, scene_num_envs=scene_args.num_envs)
            env = PeriodicVideoEnv(env, args, wandb_module)
            env.base.cfg = TrackingRunConfig(env.base.cfg)
        else:
            env.cfg = TrackingRunConfig(env.cfg)
        cfg = ppo_config(logger=args.logger, wandb_project=args.wandb_project)
        print(f'[tracking] logger={args.logger}', flush=True)
        obs, _ = env.get_observations()
        contract = dict(schema='humanoidil_g1_tracking_v1', reference_sha256=env.reference_sha256,
                        skeleton_sha256=env.skeleton_sha256, start_frame=env.start, end_frame=env.end,
                        episode_steps=env.max_episode_length, action_scale=env.scale, physics_dt=env.physics_dt,
                        decimation=env.decimation, joint_names=env.names, body_names=list(TRACK_BODIES),
                        observation_dim=obs.shape[1], action_dim=env.num_actions, reward_specs={k: list(v) for k, v in REWARD_SPECS.items()})
        (args.output/'contract.json').write_text(json.dumps(contract, indent=2)+'\n')
        (args.output/'config.json').write_text(json.dumps(dict(environment=env.cfg, ppo=cfg, rsl_rl_path=rsl_rl.__file__), indent=2, default=str)+'\n')
        print(f'[tracking] observation={tuple(obs.shape)}; actions={env.num_actions}; RSI validated', flush=True)
        if args.mode == 'train':
            run['stage'] = 'PPO training'
            if args.resume:
                validate_resume(args.resume, contract, cfg)
            runner = OnPolicyRunner(env, copy.deepcopy(cfg), log_dir=str(args.output), device=args.device)
            if args.resume:
                run.update(resume_checkpoint=str(args.resume.resolve()), **resume_runner(runner, args.resume))
                print(f'[tracking] Resuming at iteration {runner.current_learning_iteration}; adding {args.iterations} iterations', flush=True)
            run['requested_iterations'] = args.iterations
            # Reference index and remaining horizon are linked; never randomize episode length independently.
            if args.video_interval:
                original_log = runner.log
                def log_with_video(locs):
                    original_log(locs)
                    env.schedule(runner, locs['it'])
                runner.log = log_with_video
            train_with_logging(runner, args.iterations, wandb_module, video_env=env if args.video_interval else None)
            if args.video_interval:
                run.update(videos_rendered=env.video_count, video_render_failures=env.render_failures)
            run['last_iteration'] = runner.current_learning_iteration
        else:
            run['stage'] = 'physical rollout'
            policy = None
            if args.mode == 'eval':
                saved = args.checkpoint.parent/'contract.json'
                if not saved.is_file() or json.loads(saved.read_text()) != contract:
                    raise ValueError('Checkpoint tracking contract mismatch; use the same clip, frame window and episode settings')
                runner = OnPolicyRunner(env, cfg, log_dir=None, device=args.device)
                runner.load(str(args.checkpoint), load_optimizer=False)
                policy = runner.get_inference_policy(device=args.device)
            steps = min(args.smoke_steps, args.episode_steps) if args.mode == 'smoke' else args.episode_steps
            run.update(evaluate_rollout(env, obs, policy, steps, args.output, torch, args.record_env, args.checkpoint))
        run.update(status='complete', physics_steps=env.physics_steps)
        print(json.dumps(run, indent=2, allow_nan=False), flush=True)
    except BaseException as exc:
        run.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        (args.output/'run.json').write_text(json.dumps(run, indent=2, default=str, allow_nan=False)+'\n')
        launcher.app.close()


def create_run_directory(output, mode, num_envs, seed, run_name=None, exact_output=False, now=None):
    """Reserve a fresh run directory without replacing prior results."""
    output = Path(output)
    if run_name is not None and (mode != 'train' or exact_output):
        raise ValueError('--run-name requires train mode without --exact-output')
    if exact_output and mode != 'train':
        raise ValueError('--exact-output is only needed in train mode')
    if mode != 'train' or exact_output:
        output.mkdir(parents=True, exist_ok=False)
        return output
    suffix = run_name if run_name is not None else f'env{num_envs}_seed{seed}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,99}', suffix):
        raise ValueError('--run-name must contain 1–100 letters, digits, dots, underscores or hyphens and start with a letter or digit')
    timestamp = (now if now is not None else datetime.now(timezone.utc)).astimezone(timezone.utc).strftime('%Y-%m-%d_%H-%M-%SZ')
    output.mkdir(parents=True, exist_ok=True)
    base = f'{timestamp}_{suffix}'
    attempt = 0
    while True:
        path = output / (base if attempt == 0 else f'{base}_{attempt:02d}')
        try:
            path.mkdir(exist_ok=False)
            return path
        except FileExistsError:
            attempt += 1


def train_with_logging(runner, iterations, wandb_module=None, video_env=None):
    """Flush local events and finalize W&B, including when learning raises."""
    try:
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
        if video_env is not None:
            video_env.finish(runner)
    finally:
        try:
            if runner.writer is not None:
                runner.writer.close()
        finally:
            if wandb_module is not None:
                wandb_module.finish()


def validate_resume(checkpoint, contract, cfg):
    """Reject accidental changes to reference/task and PPO configuration."""
    parent = Path(checkpoint).parent
    if json.loads((parent/'contract.json').read_text()) != contract:
        raise ValueError('Resume tracking contract mismatch')
    prior = json.loads((parent/'config.json').read_text())['ppo']
    for key in ('algorithm', 'policy', 'num_steps_per_env', 'empirical_normalization'):
        if prior.get(key) != cfg.get(key):
            raise ValueError(f'Resume PPO configuration mismatch: {key}')


def resume_runner(runner, checkpoint):
    runner.load(str(checkpoint), load_optimizer=True)
    last = int(runner.current_learning_iteration)
    if last < 0:
        raise ValueError('Invalid checkpoint iteration')
    # Vendored runner saves the last completed zero-based iteration, not the next one.
    runner.current_learning_iteration = last + 1
    # PPO stores adaptive LR separately from Adam; keep both consistent.
    rates = {float(group['lr']) for group in runner.alg.optimizer.param_groups}
    if len(rates) != 1 or not all(math.isfinite(x) and x > 0 for x in rates):
        raise ValueError('Invalid or inconsistent checkpoint learning rates')
    runner.alg.learning_rate = rates.pop()
    return dict(resumed_from_iteration=last, first_iteration=last+1, restored_learning_rate=runner.alg.learning_rate)


def evaluate_rollout(env, obs, policy, steps, output, torch, record_env=None, checkpoint=None):
    """One first episode per environment, ignore later auto-reset episodes in metrics."""
    import csv
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    counts = torch.zeros(env.num_envs, device=env.device)
    success = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    start_indices = env.index.clone()
    sums = {}
    rows = []
    frames, transitions = [], []
    if record_env is not None:
        from humanoid_il.motion.tracking_record import snapshot, save_recording
        env.record_env = env.recorded_env_id = record_env
        frames.append(snapshot(env, record_env, env.state(), env.reference(env.index)))
    with torch.inference_mode():
        for step in range(steps):
            actions = policy(obs) if policy is not None else torch.zeros(env.num_envs, env.num_actions, device=env.device)
            obs, reward, done, extra = env.step(actions)
            metrics = extra['metrics']
            if record_env is not None and env.record_env is not None:
                sample = env.recorded_transition
                frames.append({k: sample[k] for k in frames[0]})
                transitions.append(sample)
                if bool(done[record_env].item()):
                    env.record_env = None
            for key, values in metrics.items():
                if key not in ('failed', 'completed'):
                    if key not in sums:
                        sums[key] = torch.zeros_like(counts)
                    sums[key] += torch.where(active, values, 0.)
            n = int(active.sum().item())
            rows.append(dict(step=step+1, active_envs=n, **{k: float(v[active].mean().item()) for k, v in metrics.items()}))
            counts += active.float()
            success |= active & metrics['completed'].bool()
            failed |= active & metrics['failed'].bool()
            active &= ~done
            if not active.any():
                break
    with (output/'rollout.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    episodes = [dict(env=i, start_frame=int(start_indices[i].item()), steps=int(counts[i].item()),
                     completed=bool(success[i].item()), failed=bool(failed[i].item()),
                     **{k: float((v[i]/counts[i]).item()) for k, v in sums.items()}) for i in range(env.num_envs)]
    (output/'episodes.json').write_text(json.dumps(episodes, indent=2, allow_nan=False)+'\n')
    # Transition-weighted mean, not a pooled RMSE across all coordinates.
    summary = dict(mode='ppo' if policy else 'zero_residual_pd', episodes=env.num_envs,
                   completed=int(success.sum().item()), failed=int(failed.sum().item()), incomplete=int(active.sum().item()),
                   mean_steps=float(counts.mean().item()), mean_step_metrics={k: float((v.sum()/counts.sum()).item()) for k, v in sums.items()})
    (output/'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    if record_env is not None:
        env.record_env = None
        save_recording(output, env, frames, transitions, checkpoint)
    return summary


if __name__ == '__main__':
    main()

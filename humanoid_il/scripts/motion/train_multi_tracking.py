"""M3.2.3–4: shared residual PPO, balanced evaluation and round-robin videos."""
import argparse
import copy
import json
import math
import sys
import traceback
from pathlib import Path

from humanoid_il.scripts.motion.train_tracking import (create_run_directory, resume_runner, train_with_logging,
                                                        validate_resume)


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--mode', choices=('train', 'eval', 'pd'), default='train')
    p.add_argument('--num-envs', '--num_envs', type=int, default=2048, help='Training robots; evaluation uses episodes-per-motion')
    p.add_argument('--episodes-per-motion', type=int, default=16)
    p.add_argument('--episode-steps', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--action-scale', type=float, default=.25)
    p.add_argument('--iterations', type=int, default=2000, help='Additional PPO iterations')
    p.add_argument('--logger', choices=('tensorboard', 'wandb'), default='tensorboard')
    p.add_argument('--wandb-project', default='HumanoidIL-MultiMotionTracking')
    p.add_argument('--run-name')
    p.add_argument('--exact-output', action='store_true')
    p.add_argument('--video-interval', type=int, default=0)
    p.add_argument('--video-model', type=Path, default=Path('../GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    p.add_argument('--video-fps', type=int, default=25)
    p.add_argument('--video-gl', choices=('egl', 'osmesa', 'glfw'), default='egl')
    p.add_argument('--video-random-start', action='store_true', help='Default: fixed midpoint of valid starts per motion')
    p.add_argument('--checkpoint', type=Path, help='Evaluation checkpoint, exact contract required')
    p.add_argument('--transfer-eval', action='store_true', help='Evaluate compatible weights on a changed motion library (no training)')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--warm-start', type=Path, help='Load compatible network weights only; fresh Adam and iteration 0')
    group.add_argument('--resume', type=Path, help='Same multi-motion task, restore optimizer and iteration')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if min(args.num_envs, args.episodes_per_motion, args.episode_steps, args.iterations) < 1 or not math.isfinite(args.action_scale) or args.action_scale <= 0:
        p.error('Positive counts and action scale required')
    if not args.manifest.is_file() or not args.wandb_project.strip():
        p.error('Existing manifest and nonempty W&B project required')
    if (args.mode == 'eval') != (args.checkpoint is not None):
        p.error('--checkpoint required only in eval mode')
    if args.transfer_eval and args.mode != 'eval':
        p.error('--transfer-eval requires eval mode')
    if args.mode != 'train' and (args.resume or args.warm_start or args.video_interval or args.logger == 'wandb'):
        p.error('Resume, warm-start, periodic video and W&B are training options')
    for checkpoint in (args.resume, args.warm_start, args.checkpoint):
        if checkpoint is not None and not checkpoint.is_file():
            p.error(f'Checkpoint not found: {checkpoint}')
    if args.video_interval < 0 or not 1 <= args.video_fps <= 50:
        p.error('Invalid video interval/fps')
    if args.video_interval and (not args.video_model.is_file() or args.video_interval*24 < args.episode_steps):
        p.error('Video requires an existing model and enough rollout steps per interval')
    if args.video_random_start and not args.video_interval:
        p.error('--video-random-start requires video')
    # Count from manifest before creating the scene. Library later validates the complete contents.
    if args.mode != 'train':
        args.num_envs = len(json.loads(args.manifest.read_text())['motions'])*args.episodes_per_motion
        if args.num_envs < 1:
            p.error('Empty motion manifest')
    try:
        args.output = create_run_directory(args.output, args.mode, args.num_envs, args.seed, args.run_name, args.exact_output)
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))
    args.headless = True
    print(f'[multi-tracking] Run directory: {args.output}', flush=True)
    launcher = AppLauncher(args)
    run = dict(status='running', stage='imports')
    try:
        import torch
        from isaaclab.utils.seed import configure_seed
        vendored = Path(__file__).resolve().parents[3]/'rsl_rl'
        sys.path.insert(0, str(vendored))
        import rsl_rl
        if not Path(rsl_rl.__file__).resolve().is_relative_to(vendored.resolve()):
            raise RuntimeError('Expected HumanoidIL vendored RSL-RL')
        from rsl_rl.runners import OnPolicyRunner
        from humanoid_il.envs.g1.g1_multi_tracking_env import G1MultiTrackingEnv
        from humanoid_il.motion.tracking import TrackingRunConfig, ppo_config
        from humanoid_il.motion.reference import sha256
        from humanoid_il.motion.multi_tracking_training import (MultiPeriodicVideoEnv, StatsEnv, contract_for,
                                                                 evaluate_balanced, validate_warm_start, warm_start_runner)
        wandb_module = None
        if args.logger == 'wandb':
            import wandb as wandb_module
        configure_seed(args.seed)
        run['stage'] = 'scene initialization / RSI'
        scene_args = copy.copy(args)
        if args.video_interval:
            scene_args.num_envs += 1
        base = G1MultiTrackingEnv(scene_args)
        if args.video_interval:
            model_hash = sha256(args.video_model)
            if any(c['gmr_model_sha256'] != model_hash for c in base.library.clips):
                raise ValueError('Video model must match known retargeting XML hash for every clip')
        base.cfg.update(num_envs=args.num_envs, scene_num_envs=scene_args.num_envs)
        base.cfg = TrackingRunConfig(base.cfg)
        obs, _ = base.get_observations()
        contract = contract_for(base, obs)
        cfg = ppo_config(logger=args.logger, wandb_project=args.wandb_project)
        (args.output/'contract.json').write_text(json.dumps(contract, indent=2)+'\n')
        (args.output/'config.json').write_text(json.dumps(dict(environment=base.cfg, ppo=cfg, rsl_rl_path=rsl_rl.__file__), indent=2, default=str)+'\n')
        (args.output/'library.json').write_text(json.dumps(base.library.summary(), indent=2)+'\n')
        if args.mode == 'train':
            run['stage'] = 'PPO training'
            video_env = MultiPeriodicVideoEnv(base, args, wandb_module) if args.video_interval else None
            env = StatsEnv(video_env if video_env is not None else base)
            if args.resume:
                validate_resume(args.resume, contract, cfg)
            if args.warm_start:
                validate_warm_start(args.warm_start, contract, cfg)
            runner = OnPolicyRunner(env, copy.deepcopy(cfg), log_dir=str(args.output), device=args.device)
            if args.resume:
                run.update(resume_checkpoint=str(args.resume.resolve()), **resume_runner(runner, args.resume))
            elif args.warm_start:
                run.update(**warm_start_runner(runner, args.warm_start))
            print(f'[multi-tracking] Starting iteration {runner.current_learning_iteration}; adding {args.iterations}', flush=True)
            if video_env is not None:
                original_log = runner.log
                def log_with_video(locs):
                    original_log(locs)
                    video_env.schedule(runner, locs['it'])
                runner.log = log_with_video
            train_with_logging(runner, args.iterations, wandb_module, video_env=video_env)
            run.update(last_iteration=runner.current_learning_iteration, requested_iterations=args.iterations)
            if video_env is not None:
                run.update(videos_rendered=video_env.video_count, video_render_failures=video_env.render_failures)
        else:
            run['stage'] = 'balanced physical evaluation'
            policy = None
            if args.checkpoint:
                validate_warm_start(args.checkpoint, contract, cfg)
                if not args.transfer_eval and json.loads((args.checkpoint.parent/'contract.json').read_text()) != contract:
                    raise ValueError('Evaluation contract mismatch; use original training manifest and settings')
                runner = OnPolicyRunner(base, copy.deepcopy(cfg), log_dir=None, device=args.device)
                runner.load(str(args.checkpoint), load_optimizer=False)
                policy = runner.get_inference_policy(device=args.device)
                run.update(evaluated_checkpoint=str(args.checkpoint.resolve()), transfer_eval=args.transfer_eval)
            run.update(evaluate_balanced(base, policy, args.output, args.episodes_per_motion))
        run.update(status='complete', physics_steps=base.physics_steps)
        print(json.dumps(run, indent=2, allow_nan=False), flush=True)
    except BaseException as exc:
        run.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        (args.output/'run.json').write_text(json.dumps(run, indent=2, default=str, allow_nan=False)+'\n')
        launcher.app.close()


if __name__ == '__main__':
    main()

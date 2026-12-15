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
    p.add_argument('--record-eval-rollouts', action='store_true', help='After evaluation, replay one successful and one failed candidate per motion where available; save pre-reset states for offline rendering')
    p.add_argument('--evaluation-suite', type=Path, help='Validate a prepared M3.3.2 suite before evaluation')
    p.add_argument('--allow-eval-horizon-change', action='store_true', help='Explicit longer-horizon transfer evaluation only')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--warm-start', type=Path, help='Load compatible network weights only; fresh Adam and iteration 0')
    group.add_argument('--resume', type=Path, help='Same multi-motion task, restore optimizer and iteration')
    # Opt-in refinement; baseline CLI and network/physical contracts stay unchanged.
    p.add_argument('--adaptive-sampling', action='store_true')
    p.add_argument('--sampling-alpha', type=float, default=.05)
    p.add_argument('--sampling-beta', type=float, default=.5)
    p.add_argument('--sampling-exponent', type=float, default=1.)
    p.add_argument('--sampling-min-duration', type=int, default=25)
    p.add_argument('--refine-exploration', action='store_true')
    p.add_argument('--refine-std', type=float, default=.5)
    p.add_argument('--std-min', type=float, default=.05)
    p.add_argument('--std-max', type=float, default=1.)
    p.add_argument('--refine-entropy', type=float, default=.0005)
    p.add_argument('--refine-lr', type=float, default=1e-4)
    p.add_argument('--training-diagnostics', action='store_true')
    p.add_argument('--smoothness-diagnostics', action='store_true', help='Measure reset-aware policy-rate motion derivatives in training or evaluation')
    p.add_argument('--allow-legacy-sampler-resume', action='store_true', help='Migrate only the completed original adaptive run from sampling_final.json; sampler RNG is new')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if min(args.num_envs, args.episodes_per_motion, args.episode_steps, args.iterations) < 1 or not math.isfinite(args.action_scale) or args.action_scale <= 0:
        p.error('Positive counts and action scale required')
    if not args.manifest.is_file() or not args.wandb_project.strip():
        p.error('Existing manifest and nonempty W&B project required')
    if (args.mode == 'eval') != (args.checkpoint is not None):
        p.error('--checkpoint required only in eval mode')
    if args.record_eval_rollouts and args.mode != 'eval':
        p.error('--record-eval-rollouts requires eval mode')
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
    refinement = args.adaptive_sampling or args.refine_exploration
    diagnostics = args.training_diagnostics or refinement or (args.smoothness_diagnostics and args.mode == 'train')
    if diagnostics and args.mode != 'train':
        p.error('Refinement and training diagnostics require train mode')
    if refinement and not (args.warm_start or args.resume):
        p.error('Refinement requires --warm-start or --resume')
    if args.allow_legacy_sampler_resume and not (args.resume and args.adaptive_sampling):
        p.error('--allow-legacy-sampler-resume requires adaptive --resume')
    if args.adaptive_sampling and not (0 < args.sampling_alpha <= 1 and 0 <= args.sampling_beta <= 1
            and math.isfinite(args.sampling_exponent) and args.sampling_exponent >= 0
            and 1 <= args.sampling_min_duration <= args.episode_steps):
        p.error('Invalid adaptive sampling parameters')
    if args.refine_exploration and not (all(math.isfinite(x) for x in (args.std_min, args.refine_std, args.std_max,
            args.refine_entropy, args.refine_lr)) and 0 < args.std_min <= args.refine_std <= args.std_max
            and args.refine_entropy >= 0 and args.refine_lr > 0):
        p.error('Invalid exploration refinement parameters')
    if args.evaluation_suite and not (args.mode == 'eval' and args.transfer_eval):
        p.error('--evaluation-suite requires --mode eval --transfer-eval')
    if args.allow_eval_horizon_change and not args.evaluation_suite:
        p.error('Long-horizon evaluation requires a validated evaluation suite')
    suite = None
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
        # Suite validation imports reference.py (SciPy/OpenBLAS). Keep it after
        # Kit startup to avoid native fork/thread-shutdown crashes during launch.
        if args.evaluation_suite:
            run['stage'] = 'evaluation suite validation'
            from humanoid_il.scripts.motion.prepare_generalization import validate_suite
            suite = validate_suite(args.evaluation_suite, args.manifest, args.checkpoint, args.episode_steps)
            if args.allow_eval_horizon_change != (suite['evaluation_horizon'] != suite['training_horizon']):
                raise ValueError('Explicit horizon override required only for longer-horizon suite')
            print(f"[multi-tracking] Evaluation suite validated: {suite['suite']}", flush=True)
            run['stage'] = 'imports'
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
        sampler = None
        if diagnostics or args.smoothness_diagnostics:
            from humanoid_il.envs.g1.g1_refinement_tracking_env import G1RefinementTrackingEnv
            from humanoid_il.motion.refinement import AdaptiveMotionSampler, RefinementStatsEnv, configure_exploration, install_exploration_projection
            base = G1RefinementTrackingEnv(scene_args)
            base.training_envs = args.num_envs
            if args.adaptive_sampling:
                sampler = AdaptiveMotionSampler(base.library, seed=args.seed + 100003, alpha=args.sampling_alpha,
                                                beta=args.sampling_beta, exponent=args.sampling_exponent,
                                                min_duration=args.sampling_min_duration)
                base.sampler = sampler
        else:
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
        if args.refine_exploration:
            cfg['algorithm'].update(entropy_coef=args.refine_entropy, learning_rate=args.refine_lr)
        refinement_cfg = dict(adaptive_sampling=args.adaptive_sampling, refine_exploration=args.refine_exploration,
                              diagnostics=diagnostics, smoothness_diagnostics=args.smoothness_diagnostics, sampling_alpha=args.sampling_alpha, sampling_beta=args.sampling_beta,
                              sampling_exponent=args.sampling_exponent, sampling_min_duration=args.sampling_min_duration,
                              refine_std=args.refine_std, std_min=args.std_min, std_max=args.std_max,
                              refine_entropy=args.refine_entropy, refine_lr=args.refine_lr)
        (args.output/'contract.json').write_text(json.dumps(contract, indent=2)+'\n')
        (args.output/'config.json').write_text(json.dumps(dict(environment=base.cfg, ppo=cfg, refinement=refinement_cfg, rsl_rl_path=rsl_rl.__file__), indent=2, default=str)+'\n')
        (args.output/'library.json').write_text(json.dumps(base.library.summary(), indent=2)+'\n')
        if args.mode == 'train':
            run['stage'] = 'PPO training'
            video_env = MultiPeriodicVideoEnv(base, args, wandb_module) if args.video_interval else None
            training_env = video_env if video_env is not None else base
            env = RefinementStatsEnv(training_env, sampler) if diagnostics else StatsEnv(training_env)
            if args.resume:
                validate_resume(args.resume, contract, cfg)
                from humanoid_il.motion.refinement_checkpoint import validate_refinement_resume
                validate_refinement_resume(args.resume, refinement_cfg, args.num_envs, args.seed)
            if args.warm_start:
                validate_warm_start(args.warm_start, contract, cfg)
            runner = OnPolicyRunner(env, copy.deepcopy(cfg), log_dir=str(args.output), device=args.device)
            if args.resume:
                run.update(resume_checkpoint=str(args.resume.resolve()), **resume_runner(runner, args.resume))
                if refinement:
                    from humanoid_il.motion.refinement_checkpoint import restore_refinement_state
                    run.update(restore_refinement_state(runner, args.resume, sampler, refinement_cfg,
                                                        allow_legacy=args.allow_legacy_sampler_resume))
            elif args.warm_start:
                run.update(**warm_start_runner(runner, args.warm_start))
            if diagnostics:
                env.policy = runner.alg.policy
            hook = None
            if args.refine_exploration:
                if args.resume:
                    hook = install_exploration_projection(runner, args.std_min, args.std_max)
                    run['noise_restored'] = runner.alg.policy.log_std.detach().exp().cpu().tolist()
                    print(f"[refinement] Restored learned log-std; bounds [{args.std_min}, {args.std_max}]", flush=True)
                else:
                    hook, noise_reset = configure_exploration(runner, args.refine_std, args.std_min, args.std_max)
                    run['noise_reset'] = noise_reset
                    print(f"[refinement] Reset log-std to {args.refine_std}; bounds [{args.std_min}, {args.std_max}]", flush=True)
            if refinement:
                from humanoid_il.motion.refinement_checkpoint import install_refinement_checkpoint_writer
                install_refinement_checkpoint_writer(runner, sampler, refinement_cfg)
                run['refinement_checkpoint_schema'] = 'humanoidil_refinement_checkpoint_v1'
            if sampler is not None:
                run['sampling_initial'] = sampler.report()
                # Fresh RSI episodes drawn from the restored/current distribution, not old simulator states.
                with torch.inference_mode():
                    base.reset()
                print(f"[refinement] Initial sampling probabilities: {sampler.probabilities.cpu().tolist()}", flush=True)
            run['refinement'] = refinement_cfg
            print(f'[multi-tracking] Starting iteration {runner.current_learning_iteration}; adding {args.iterations}', flush=True)
            if video_env is not None:
                original_log = runner.log
                def log_with_video(locs):
                    original_log(locs)
                    video_env.schedule(runner, locs['it'])
                runner.log = log_with_video
            try:
                train_with_logging(runner, args.iterations, wandb_module, video_env=video_env)
            finally:
                if hook is not None:
                    hook.remove()
            if sampler is not None:
                (args.output/'sampling_final.json').write_text(json.dumps(sampler.report(), indent=2, allow_nan=False)+'\n')
            run.update(last_iteration=runner.current_learning_iteration, requested_iterations=args.iterations)
            if video_env is not None:
                run.update(videos_rendered=video_env.video_count, video_render_failures=video_env.render_failures)
        else:
            run['stage'] = 'balanced physical evaluation'
            run['smoothness_diagnostics'] = args.smoothness_diagnostics
            if suite is not None:
                run['evaluation_suite'] = suite
            policy = None
            if args.checkpoint:
                validate_warm_start(args.checkpoint, contract, cfg, allow_horizon_change=args.allow_eval_horizon_change)
                if not args.transfer_eval and json.loads((args.checkpoint.parent/'contract.json').read_text()) != contract:
                    raise ValueError('Evaluation contract mismatch; use original training manifest and settings')
                runner = OnPolicyRunner(base, copy.deepcopy(cfg), log_dir=None, device=args.device)
                runner.load(str(args.checkpoint), load_optimizer=False)
                policy = runner.get_inference_policy(device=args.device)
                run.update(evaluated_checkpoint=str(args.checkpoint.resolve()), transfer_eval=args.transfer_eval)
            run.update(evaluate_balanced(base, policy, args.output, args.episodes_per_motion))
            if args.record_eval_rollouts:
                run['evaluation_physics_steps'] = base.physics_steps
                run['stage'] = 'evaluation rollout recording'
                from humanoid_il.motion.evaluation_recording import record_evaluation
                recording = record_evaluation(base, policy, args.output, args.checkpoint, args.episodes_per_motion)
                run.update(recorded_rollouts=len(recording['recordings']), replay_physics_steps=recording['replay_physics_steps'])
                run['stage'] = 'balanced physical evaluation and rollout recording'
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

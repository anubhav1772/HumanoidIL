"""Run a saved BC student (or expert reference) in the original G1 environment."""
import argparse
import hashlib
import json
import traceback
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    from humanoid_il.scripts.expert.expert_env import add_expert_args, make_env

    parser = argparse.ArgumentParser(description=__doc__)
    add_expert_args(parser)
    parser.set_defaults(checkpoint=None, num_envs=1, seed=2028, steps=1000)
    parser.add_argument('--policy', choices=['student', 'expert'], default='student')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--velocity', nargs=3, type=float, metavar=('VX', 'VY', 'YAW'), help='Fixed body-frame velocity command; omit for original sampled commands')
    parser.add_argument('--record-video', action='store_true')
    parser.add_argument('--video-steps', type=int, default=500, help='Number of policy steps captured after warmup')
    parser.add_argument('--video-stride', type=int, default=2, help='Capture every N policy steps')
    parser.add_argument('--log-interval', type=int, default=50)
    parser.add_argument('--expert-disagreement', action='store_true', help='Query the original expert on student observations without executing expert actions')
    parser.add_argument('--reference-expert-checkpoint', type=Path, default=Path('checkpoints/g1/expert/policy.pt'))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.checkpoint is None or not args.checkpoint.is_file():
        parser.error('--checkpoint must point to an existing policy file')
    if args.expert_disagreement and args.policy != 'student':
        parser.error('--expert-disagreement requires --policy student')
    if args.expert_disagreement and not args.reference_expert_checkpoint.is_file():
        parser.error('--reference-expert-checkpoint must point to an existing expert policy')
    if args.task != 'g1_loco':
        parser.error('This playback script currently supports only g1_loco')
    if min(args.steps, args.num_envs, args.log_interval, args.video_steps, args.video_stride) < 1:
        parser.error('Step counts, environment count and intervals must be positive')
    if args.record_video and (args.num_envs != 1 or args.steps < args.video_steps + 5 or args.video_steps < args.video_stride):
        parser.error('Recording requires one environment, steps >= video-steps + 5, and video-steps >= video-stride')
    if args.record_video and getattr(args, 'visualizer', None) is not None:
        parser.error('Omit --visualizer/--viz when recording: the script configures headless Kit')
    args.output.mkdir(parents=True, exist_ok=False)
    # Keep the legacy constructor compatible. For recording, use on-demand rendering.
    if args.record_video:
        args.enable_cameras = True
        args.headless = True
    elif not hasattr(args, 'headless'):
        args.headless = not bool(getattr(args, 'visualizer', None) not in (None, [], ['none'], 'none'))

    launcher = AppLauncher(args)
    if args.record_video:
        args.headless = True
    try:
        import numpy as np
        import torch
        from humanoid_il.evaluation.contract import check_contract
        from humanoid_il.evaluation.rollout import RolloutMetrics
        from humanoid_il.expert.rl_expert import RLExpert
        from humanoid_il.scripts.bc.common import restore_model

        def tensor(x):
            return x.torch if hasattr(x, 'torch') else x

        def cpu(x):
            return tensor(x).detach().cpu().numpy().copy()

        visualizers = None
        if args.record_video:
            from isaaclab_visualizers.kit import KitVisualizerCfg
            visualizers = [
                KitVisualizerCfg(
                    origin_type="world",
                    eye=(3.5, -4.5, 2.2),
                    lookat=(0.0, 0.0, 0.8),
                    window_width=1280,
                    window_height=720,
                    background_color=(0.15, 0.18, 0.22),
                    headless=True,
                )
            ]      
        env = make_env(args, visualizer_cfgs=visualizers)
        obs, _ = env.get_observations()
        obs = tensor(obs)
        actual = dict(task=args.task, obs_dim=obs.shape[-1], action_dim=env.num_actions,
                      history_length=env.cfg.robot.actor_obs_history_length, policy_dt=float(env.step_dt),
                      observation_joint_names=list(env.robot.data.joint_names),
                      action_joint_names=[env.robot.data.joint_names[i] for i in env.action_control_joint_ids],
                      action_scale=float(env.action_scale))
        torch.set_float32_matmul_precision('highest')
        epoch, teacher_hash = None, None
        expert_reference, disagreement = None, None
        reference_hash, offline_mse = None, None
        if args.policy == 'student':
            policy, state = restore_model(args.checkpoint, env.device)
            source = state['dataset_contract']['source_contract']
            check_contract(source, actual)
            epoch = state['epoch']
            teacher_hash = source['checkpoint_sha256']
            if args.expert_disagreement:
                from humanoid_il.evaluation.disagreement import ExpertDisagreement

                reference_hash = hashlib.sha256(args.reference_expert_checkpoint.read_bytes()).hexdigest()
                if reference_hash != teacher_hash:
                    raise ValueError('Reference expert does not match the student training expert')
                expert_reference = RLExpert(args.reference_expert_checkpoint, env.device, obs_dim=actual['obs_dim'], action_dim=actual['action_dim'])
                disagreement = ExpertDisagreement(actual['action_joint_names'], env.step_dt)
                offline_mse = state.get('validation', {}).get('mse')
                if offline_mse is not None:
                    offline_mse = float(offline_mse)
                print(f'Expert disagreement enabled | reference={args.reference_expert_checkpoint}', flush=True)
        else:
            policy = RLExpert(args.checkpoint, env.device, obs_dim=actual['obs_dim'], action_dim=actual['action_dim'])
        run = dict(policy=args.policy, checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   checkpoint_epoch=epoch, expert_training_checkpoint_sha256=teacher_hash, seed=args.seed, clean=args.clean, fixed_velocity=args.velocity,
                   num_envs=env.num_envs, requested_steps=args.steps, runtime_contract=actual, raw_action_limit=float(env.clip_actions), status='running')
        run.update(expert_disagreement=args.expert_disagreement,
                   reference_expert_checkpoint=str(args.reference_expert_checkpoint) if disagreement is not None else None,
                   reference_expert_checkpoint_sha256=reference_hash, checkpoint_validation_mse=offline_mse)

        def save_status(status):
            run['status'] = status
            (args.output/'run.json').write_text(json.dumps(run, indent=2, allow_nan=False)+'\n')
        save_status('running')
        metrics = RolloutMetrics(env.num_envs, env.num_actions, env.step_dt, float(env.clip_actions))
        recorder = None
        try:
            if args.record_video:
                from isaaclab.envs.utils.video_recorder import VideoRecorder
                from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
                recorder = VideoRecorder(VideoRecorderCfg(source='visualizer:kit', output_dir=str(args.output/'videos'),
                    output_filename_prefix=args.policy, video_length=args.video_steps, video_interval=0, step_offset=5, frame_stride=args.video_stride), env)
            print(f"{args.policy} | obs={tuple(obs.shape)} | action_dim={env.num_actions} | dt={env.step_dt} | clean={args.clean}", flush=True)
            with torch.inference_mode():
                for step in range(args.steps):
                    if not launcher.app.is_running():
                        break
                    # Snapshot same-time commands and physical velocities before env.step resets or resamples.
                    command = cpu(env.command_generator.command[:, :3])
                    velocity = np.concatenate((cpu(env.robot.data.root_lin_vel_b[:, :2]), cpu(env.robot.data.root_ang_vel_b[:, 2:3])), axis=1)
                    if not torch.isfinite(obs).all():
                        raise ValueError(f'Nonfinite observation at step {step}')
                    actions = policy(obs)

                    if step % 50 == 0:
                        wb_cmd = cpu(env.wb_command_generator.command[0])
                        root_height = float(cpu(env.robot.data.root_pos_w[0, 2]))

                        print(
                            f"t={step * env.step_dt:.2f}s | WB command | "
                            f"left_hand={wb_cmd[:3]} | "
                            f"right_hand={wb_cmd[3:6]} | "
                            f"rpy={wb_cmd[6:9]} | "
                            f"height_cmd={wb_cmd[9]:.3f} | "
                            f"root_height={root_height:.3f}",
                            flush=True
                        )

                    if actions.shape != (env.num_envs, env.num_actions) or not torch.isfinite(actions).all():
                        raise ValueError(f'Invalid policy action at step {step}')
                    a = cpu(actions)
                    if disagreement is not None:
                        # Query the frozen expert on the same pre-step student observation.
                        expert_actions = expert_reference(obs)
                        if expert_actions.shape != actions.shape or not torch.isfinite(expert_actions).all():
                            raise ValueError(f'Invalid reference expert action at step {step}')
                        expert_a = cpu(expert_actions)

                    # Only the original policy (student in diagnostic mode) controls the robot.
                    obs, reward, done, _ = env.step(actions)
                    obs = tensor(obs)
                    done_np, timeout_np = cpu(done), cpu(env.time_out_buf)
                    metrics.update(a, cpu(reward), done_np, timeout_np, command, velocity)
                    if disagreement is not None:
                        disagreement.update(a, expert_a, done_np, timeout_np)
                    if recorder is not None and step < args.video_steps + 5:
                        # Follow the robot in world coordinates, rather than let it walk out of view.
                        pos = cpu(env.robot.data.root_pos_w[0])
                        env.sim.set_camera_view(tuple((pos + np.array([2.4, -2.8, 1.2])).tolist()), tuple(pos.tolist()))
                        recorder.step()
                    if (step+1) % args.log_interval == 0 or step+1 == args.steps:
                        s = metrics.summary()
                        diagnostic = ''
                        if disagreement is not None:
                            online_mse = disagreement.joint_sse.sum() / (len(disagreement.rows) * env.num_envs * env.num_actions)
                            diagnostic = f' online_mse={online_mse:.6f}'
                        print(f"step={step+1}/{args.steps} reward={s['mean_step_reward']:.4f} "
                              f"timeouts={s['timeout_count']} premature={s['premature_count']} "
                              f"vel_rmse={s['planar_velocity_rmse']:.4f} max_action={s['max_raw_action']:.3f}{diagnostic}", flush=True)
            if recorder is not None:
                recorder.close()
                recorder = None
                videos = list((args.output/'videos').glob('*.mp4'))
                if not videos or not all(v.stat().st_size > 0 for v in videos):
                    raise RuntimeError('Recording produced no nonempty MP4; inspect Isaac Lab recorder warnings')
            if disagreement is not None:
                report = disagreement.save(args.output)
                if report is not None:
                    report['checkpoint_validation_mse'] = offline_mse
                    report['online_to_checkpoint_validation_mse_ratio'] = (report['online_mse'] / offline_mse
                        if offline_mse is not None and offline_mse > 0 else None)
                    (args.output/'disagreement.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
                    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
            save_status('complete' if len(metrics.rows) == args.steps else 'stopped_early')
        except BaseException:
            save_status('failed')
            if disagreement is not None:
                try:
                    disagreement.save(args.output)
                except Exception:
                    traceback.print_exc()
            raise
        finally:
            if recorder is not None:
                recorder.close()
            metrics.save_csv(args.output)
            (args.output/'metrics.json').write_text(json.dumps(metrics.summary(), indent=2, allow_nan=False)+'\n')
        print(json.dumps(metrics.summary(), indent=2), flush=True)
        print(f'Saved rollout to {args.output}', flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    else:
        launcher.app.close()


if __name__ == '__main__':
    main()

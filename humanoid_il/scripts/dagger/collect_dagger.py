"""Collect expert labels on states visited by a student / expert mixture."""
import argparse
import json
from pathlib import Path


def mix_actions(student, expert, beta, generator):
    import torch
    if not 0 <= beta <= 1 or student.shape != expert.shape or student.ndim != 2:
        raise ValueError('Invalid mixing inputs')
    teacher = torch.rand(student.shape[0], device=student.device, generator=generator) < beta
    return torch.where(teacher[:, None], expert, student), teacher


def main():
    from isaaclab.app import AppLauncher
    from humanoid_il.scripts.expert.expert_env import add_expert_args, make_env

    p = argparse.ArgumentParser(description=__doc__)
    add_expert_args(p)  # --checkpoint denotes the expert, as in collect_expert.py
    p.set_defaults(num_envs=512, steps=1000, seed=3001)
    p.add_argument('--student-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iteration', type=int, required=True)
    p.add_argument('--beta', type=float, default=0.0)
    p.add_argument('--velocity', nargs=3, type=float)
    p.add_argument('--log-interval', type=int, default=50)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.task != 'g1_loco' or min(args.iteration, args.num_envs, args.steps, args.log_interval) < 1 or not 0 <= args.beta <= 1:
        p.error('Invalid task, counts or beta')
    if args.output.exists() or not args.student_checkpoint.is_file() or not args.checkpoint.is_file():
        p.error('Require a new output directory and existing student/expert checkpoints')
    args.headless = True
    launcher = AppLauncher(args)
    writer = None
    success = False
    try:
        import torch
        from humanoid_il.dataset.dagger_dataset import RoundWriter, file_hash
        from humanoid_il.evaluation.contract import check_contract
        from humanoid_il.expert.rl_expert import RLExpert
        from humanoid_il.scripts.bc.common import restore_model

        def tensor(x):
            return x.torch if hasattr(x, 'torch') else x

        def cpu(x):
            return tensor(x).detach().cpu().numpy().copy()

        env = make_env(args)
        obs, _ = env.get_observations()
        obs = tensor(obs)
        torch.set_float32_matmul_precision('highest')
        student, state = restore_model(args.student_checkpoint, env.device)
        contract = state['dataset_contract']
        source = contract['source_contract']
        actual = dict(task=args.task, obs_dim=obs.shape[-1], action_dim=env.num_actions,
                      history_length=env.cfg.robot.actor_obs_history_length, policy_dt=float(env.step_dt),
                      observation_joint_names=list(env.robot.data.joint_names),
                      action_joint_names=[env.robot.data.joint_names[i] for i in env.action_control_joint_ids],
                      action_scale=float(env.action_scale))
        check_contract(source, actual)
        expert_hash = file_hash(args.checkpoint)
        if expert_hash != source['checkpoint_sha256']:
            raise ValueError('Expert differs from original demonstration teacher')
        prior = state.get('dagger')
        if (prior is None and args.iteration != 1) or (prior is not None and (prior['method'] != 'dagger' or prior['iteration'] != args.iteration-1 or prior['completed_updates'] != prior['requested_updates'])):
            raise ValueError('Collection iteration must follow parent checkpoint')
        expert = RLExpert(args.checkpoint, env.device, obs_dim=actual['obs_dim'], action_dim=actual['action_dim'])
        rng = torch.Generator(device=obs.device).manual_seed(args.seed+100000)
        meta = dict(iteration=args.iteration, beta=args.beta, seed=args.seed, clean=args.clean, fixed_velocity=args.velocity,
                    student_checkpoint=str(args.student_checkpoint), student_checkpoint_sha256=file_hash(args.student_checkpoint),
                    expert_checkpoint=str(args.checkpoint), expert_checkpoint_sha256=expert_hash, dataset_contract=contract,
                    runtime_contract=actual, raw_action_limit=float(env.clip_actions))
        writer = RoundWriter(args.output, env.num_envs, args.steps, actual['obs_dim'], actual['action_dim'], meta)
        with torch.inference_mode():
            for step in range(args.steps):
                if not launcher.app.is_running():
                    raise RuntimeError('Simulation stopped before collection completed')
                if not torch.isfinite(obs).all():
                    raise ValueError(f'Nonfinite observation at step {step}')
                a_student = student(obs)
                a_expert = expert(obs)
                if a_student.shape != a_expert.shape or not torch.isfinite(a_student).all():
                    raise ValueError(f'Invalid student action at step {step}')
                executed, teacher = mix_actions(a_student, a_expert, args.beta, rng)
                # Snapshot BEFORE env.step; simulation may mutate observation buffers and reset environments.
                pre = (cpu(obs), cpu(a_expert), cpu(a_student), cpu(executed))
                obs, reward, done, _ = env.step(executed)
                obs = tensor(obs)
                writer.append(*pre, cpu(reward).reshape(-1), cpu(done).reshape(-1), cpu(env.time_out_buf).reshape(-1), cpu(teacher))
                if (step+1) % args.log_interval == 0 or step+1 == args.steps:
                    print(f'step={step+1}/{args.steps} rows={writer.count} premature={writer.done_count-writer.timeout_count} '
                          f'online_mse={writer.sse/(writer.count*env.num_actions):.6f} expert_max={writer.expert_max:.3f}', flush=True)
        success = True
    finally:
        try:
            if writer is not None:
                report = writer.finish(success)
                print(json.dumps(report, indent=2), flush=True)
                print(f'Saved DAgger round to {args.output}', flush=True)
        finally:
            launcher.app.close()


if __name__ == '__main__':
    main()

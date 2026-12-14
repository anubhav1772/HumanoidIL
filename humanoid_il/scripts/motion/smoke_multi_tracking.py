"""Validate multi-motion RSI and asynchronous auto-reset in Isaac Lab (no PPO training)."""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    p.add_argument('--num-envs', '--num_envs', type=int, default=16)
    p.add_argument('--episode-steps', type=int, default=200)
    p.add_argument('--steps', type=int, default=220, help='Physical policy steps, not PPO iterations')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--action-scale', type=float, default=.25)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if min(args.num_envs, args.episode_steps, args.steps) < 1 or not math.isfinite(args.action_scale) or args.action_scale <= 0:
        p.error('Positive counts, horizon and action scale required')
    if not args.manifest.is_file():
        p.error('Manifest does not exist')
    args.output.mkdir(parents=True, exist_ok=False)
    args.headless = True
    launcher = AppLauncher(args)
    report = dict(status='running', stage='imports')
    try:
        import torch
        from isaaclab.utils.seed import configure_seed

        vendored = Path(__file__).resolve().parents[3] / 'rsl_rl'
        if not (vendored/'rsl_rl'/'runners'/'on_policy_runner.py').is_file():
            raise RuntimeError('Missing vendored RSL-RL directory')
        sys.path.insert(0, str(vendored))
        import rsl_rl
        if not Path(rsl_rl.__file__).resolve().is_relative_to(vendored.resolve()):
            raise RuntimeError(f'Unexpected RSL-RL import: {rsl_rl.__file__}')
        from humanoid_il.envs.g1.g1_multi_tracking_env import G1MultiTrackingEnv

        configure_seed(args.seed)
        report['stage'] = 'scene initialization / RSI'
        env = G1MultiTrackingEnv(args)
        (args.output/'library.json').write_text(json.dumps(env.library.summary(), indent=2)+'\n')
        with torch.inference_mode():
            report.update(run_checks(env, args.steps, torch))
        report.update(status='complete', stage='physical rollout', physics_steps=env.physics_steps)
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    except BaseException as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        (args.output/'run.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        launcher.app.close()


def run_checks(env, steps, torch):
    lib, n = env.library, env.num_envs
    if lib.num_motions < 2 or n < max(2, lib.num_motions):
        raise ValueError('Smoke needs at least two clips and at least one robot per clip')
    ids = env.all_ids
    # Deterministic coverage: every clip gets at least one robot, all at last legal start.
    # This exercises the terminal-frame boundary if a robot survives the full horizon.
    assigned = ids % lib.num_motions
    starts = lib.ends[assigned] - lib.episode_steps - 1
    env.reset(motion_ids=assigned, start_frames=starts)
    torch.testing.assert_close(env.motion_ids, assigned)
    torch.testing.assert_close(env.frame_ids, starts)
    initial_hist = torch.bincount(env.motion_ids, minlength=lib.num_motions)
    # Change just robot zero to a different clip. No integration occurs during reset.
    old_motion, old_frames = env.motion_ids.clone(), env.frame_ids.clone()
    old_start, old_offset = env.start_frames.clone(), env.offset.clone()
    old_age, old_previous = env.episode_length_buf.clone(), env.previous.clone()
    old_state = {k: v.clone() for k, v in env.state().items()}
    selected = ids[:1]
    new_motion = (old_motion[:1] + 1) % lib.num_motions
    new_start = lib.starts[new_motion]
    env.reset(selected, motion_ids=new_motion, start_frames=new_start)
    torch.testing.assert_close(env.motion_ids[:1], new_motion)
    torch.testing.assert_close(env.frame_ids[:1], new_start)
    for after, before in ((env.motion_ids, old_motion), (env.frame_ids, old_frames),
                          (env.start_frames, old_start), (env.offset, old_offset),
                          (env.episode_length_buf, old_age), (env.previous, old_previous)):
        torch.testing.assert_close(after[1:], before[1:], rtol=0, atol=0)
    for k, v in env.state().items():
        torch.testing.assert_close(v[1:], old_state[k][1:], rtol=0, atol=1e-2 if k in ('vel', 'joint_vel') else 2e-3)
    obs, _ = env.get_observations()
    assert obs.shape == (n, 214) and torch.isfinite(obs).all()
    transitions = torch.zeros(lib.num_motions, dtype=torch.long, device=lib.device)
    failed, completed, resets, switches = (torch.zeros_like(transitions) for _ in range(4))
    actions = torch.zeros(n, env.num_actions, device=lib.device)
    for step in range(steps):
        old_m = env.motion_ids.clone()
        old_k = env.frame_ids.clone()
        old_s = env.start_frames.clone()
        old_offset = env.offset.clone()
        old_age = env.episode_length_buf.clone()
        obs, reward, done, extra = env.step(actions)
        assert obs.shape == (n, 214) and reward.shape == done.shape == (n,)
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        torch.testing.assert_close(extra['motion_ids'], old_m)
        torch.testing.assert_close(extra['start_frames'], old_s)
        torch.testing.assert_close(extra['frame_ids'], old_k + 1)
        assert ((old_k + 1 < lib.ends[old_m]) & (old_k + 1 >= lib.starts[old_m])).all()
        metrics = extra['metrics']
        failed_mask, complete_mask = metrics['failed'].bool(), metrics['completed'].bool()
        assert torch.equal(done.bool(), failed_mask | complete_mask)
        assert not (failed_mask & complete_mask).any()
        live = ~done.bool()
        ended = ~live
        for after, before in ((env.motion_ids, old_m), (env.start_frames, old_s), (env.offset, old_offset)):
            torch.testing.assert_close(after[live], before[live], rtol=0, atol=0)
        torch.testing.assert_close(env.frame_ids[live], old_k[live] + 1)
        torch.testing.assert_close(env.episode_length_buf[live], old_age[live] + 1)
        assert (env.episode_length_buf[ended] == 0).all()
        assert (env.previous[ended] == 0).all()
        torch.testing.assert_close(env.frame_ids[ended], env.start_frames[ended])
        assert ((env.frame_ids == env.start_frames + env.episode_length_buf)
                & (env.start_frames >= lib.starts[env.motion_ids])
                & (env.start_frames + lib.episode_steps < lib.ends[env.motion_ids])).all()
        transitions += torch.bincount(old_m, minlength=lib.num_motions)
        failed += torch.bincount(old_m[failed_mask], minlength=lib.num_motions)
        completed += torch.bincount(old_m[complete_mask], minlength=lib.num_motions)
        resets += torch.bincount(old_m[ended], minlength=lib.num_motions)
        switches += torch.bincount(old_m[ended & (env.motion_ids != old_m)], minlength=lib.num_motions)
        if (step + 1) % 50 == 0 or step + 1 == steps:
            print(f'[multi-tracking] {step+1}/{steps} policy steps; resets={int(resets.sum().item())}', flush=True)
    # Counts refer to pre-reset motion IDs, not the newly sampled motion.
    return dict(num_envs=n, observation_dim=214, action_dim=env.num_actions, policy_steps=steps,
                total_transitions=int(transitions.sum().item()), initial_histogram=initial_hist.tolist(),
                partial_reset_isolation='passed', rsi_readback='passed', frame_boundary_checks='passed',
                auto_reset_count=int(resets.sum().item()), motion_switch_count=int(switches.sum().item()),
                auto_reset_exercised=bool(resets.sum().item()),
                per_motion=[dict(name=c['name'], transitions=int(transitions[i].item()),
                                 completed=int(completed[i].item()), failed=int(failed[i].item()),
                                 resets=int(resets[i].item()), switches=int(switches[i].item()))
                            for i, c in enumerate(lib.clips)], controller='zero_residual_pd')


if __name__ == '__main__':
    main()

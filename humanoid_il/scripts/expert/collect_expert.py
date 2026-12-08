import argparse
import hashlib
import json
import traceback
from pathlib import Path
from uuid import uuid4

from isaaclab.app import AppLauncher
from humanoid_il.scripts.expert.expert_env import add_expert_args, make_env


def main():
    parser = argparse.ArgumentParser(description="Collect parallel expert demonstrations")
    add_expert_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk_steps", type=int, default=100)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    # Compatibility with the legacy environment constructor.
    if not hasattr(args, "headless"):
        args.headless = True

    # Prevent overwriting an existing dataset.
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")

    launcher = AppLauncher(args)

    try:
        import torch
        from humanoid_il.dataset.buffer import DemonstrationBuffer
        from humanoid_il.expert.rl_expert import RLExpert

        env = make_env(args)
        print("[INFO] Environment created", flush=True)

        expert = RLExpert(args.checkpoint, env.device, action_dim=env.num_actions)
        print("[INFO] Expert loaded", flush=True)

        obs, _ = env.get_observations()

        # Validate teacher compatibility before allocating the buffer.
        actions = expert(obs)

        print(f"[INFO] Observation shape: {tuple(obs.shape)}", flush=True)
        print(f"[INFO] Action shape: {tuple(actions.shape)}", flush=True)

        buffer = DemonstrationBuffer(
            args.output, env.num_envs, obs.shape[-1],
            env.num_actions, args.chunk_steps
        )

        metadata = {
            "run_id": str(uuid4()),
            "source": "rl_expert",
            "task": args.task,
            "seed": args.seed,
            "num_envs": env.num_envs,
            "requested_steps": args.steps,
            "obs_dim": obs.shape[-1],
            "action_dim": env.num_actions,
            "policy_dt": env.step_dt,
            "history_length": env.cfg.robot.actor_obs_history_length,
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "observation_joint_names": list(env.robot.data.joint_names),
            "action_joint_names": [env.robot.data.joint_names[i] for i in env.action_control_joint_ids],
            "action_scale": float(env.action_scale),
            "clean": args.clean,
            "status": "collecting",
        }

        metadata_path = args.output / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))

        completed_steps = 0

        try:
            with torch.inference_mode():
                for step in range(args.steps):

                    obs_t = obs.clone()
                    expert_action = expert(obs_t)
                    action_t = expert_action.clone()

                    obs, reward, done, _ = env.step(action_t)

                    # Read the current timeout buffer, not potentially stale extras.
                    buffer.append(
                        obs_t.cpu().numpy(),
                        expert_action.cpu().numpy(),
                        action_t.cpu().numpy(),
                        reward.cpu().numpy(),
                        done.cpu().numpy(),
                        env.time_out_buf.cpu().numpy()
                    )

                    completed_steps += 1

                    if completed_steps % args.chunk_steps == 0:
                        print(
                            f"steps={completed_steps}/{args.steps} "
                            f"transitions={buffer.total} "
                            f"reward={reward.mean().item():.4f} "
                            f"resets={buffer.done_count} "
                            f"timeouts={buffer.timeout_count} "
                            f"terminations={buffer.done_count - buffer.timeout_count}",
                            flush=True
                        )

            buffer.flush()
            metadata["status"] = "complete" if completed_steps == args.steps else "stopped_early"

        except BaseException:
            metadata["status"] = "failed"
            raise

        finally:
            metadata.update(
                completed_steps=completed_steps,
                transitions=buffer.total,
                shards=buffer.shard,
                done_count=buffer.done_count,
                timeout_count=buffer.timeout_count
            )

            metadata_path.write_text(json.dumps(metadata, indent=2))

        print(f"[INFO] Saved {buffer.total} transitions to {args.output}", flush=True)

    except BaseException:
        traceback.print_exc()
        raise

    else:
        launcher.app.close()


if __name__ == "__main__":
    main()

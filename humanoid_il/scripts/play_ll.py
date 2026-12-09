# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

import argparse
import json
import os

import torch
from isaaclab.app import AppLauncher
from rsl_rl.runners import OnPolicyRunner

from humanoid_il.utils.task_registry import task_registry

# local imports
import humanoid_il.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
# Evaluation options (similar to play_wm evaluate)
parser.add_argument("--evaluate", action="store_true", help="Enable evaluation mode to compute average reward.")
parser.add_argument("--eval_steps", type=int, default=100, help="Number of steps to run for evaluation (average reward computed over these steps).")
parser.add_argument("--test", action="store_true", help="Enable test mode to compute average reward.")
parser.add_argument("--export_only", action="store_true", help="Export policy and deployment metadata without running evaluation.")
parser.add_argument("--export_metadata_only", action="store_true", help="Export deployment metadata without loading a training checkpoint.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

from humanoid_il.envs import *  # noqa:F401, F403
from humanoid_il.utils.cli_args import update_rsl_rl_cfg


def export_deployment_metadata(env, export_dir, task):
    os.makedirs(export_dir, exist_ok=True)

    robot_data = env.robot.data
    joint_names = list(robot_data.joint_names)
    action_joint_ids = [int(idx) for idx in env.action_control_joint_ids]

    deployment_info = {
        "task": task,

        "observation_joint_names": joint_names,
        "action_joint_names": [joint_names[idx] for idx in action_joint_ids],
        "action_joint_ids": action_joint_ids,

        "default_joint_pos": robot_data.default_joint_pos[0].cpu().tolist(),
        "default_joint_vel": robot_data.default_joint_vel[0].cpu().tolist(),

        "stiffness": robot_data.joint_stiffness[0].cpu().tolist(),
        "damping": robot_data.joint_damping[0].cpu().tolist(),
        "effort_limits": robot_data.joint_effort_limits[0].cpu().tolist(),
        "velocity_limits": robot_data.joint_vel_limits[0].cpu().tolist(),
        "armature": robot_data.joint_armature[0].cpu().tolist(),
        "joint_friction": robot_data.joint_friction_coeff[0].cpu().tolist(),

        "default_root_state": robot_data.default_root_state[0].cpu().tolist(),

        "physics_dt": env.physics_dt,
        "policy_dt": env.step_dt,
        "decimation": env.cfg.sim.decimation,

        "action_scale": env.action_scale,
        "clip_actions": env.clip_actions,
        "clip_observations": env.clip_obs,

        "history_length": env.cfg.robot.actor_obs_history_length,

        "observation_scales": {
            "ang_vel": env.obs_scales.ang_vel,
            "projected_gravity": env.obs_scales.projected_gravity,
            "commands": env.obs_scales.commands,
            "joint_pos": env.obs_scales.joint_pos,
            "joint_vel": env.obs_scales.joint_vel,
            "actions": env.obs_scales.actions,
        },

        "action_delay": {
            "enabled": env.cfg.domain_rand.action_delay.enable,
            "params": env.cfg.domain_rand.action_delay.params,
        },
    }

    metadata_path = os.path.join(export_dir, "deployment_info.json")

    with open(metadata_path, "w") as f:
        json.dump(deployment_info, f, indent=4)

    print(f"[INFO] Deployment metadata exported to: {metadata_path}", flush=True)


def play():
    runner: OnPolicyRunner
    env_cfg: BaseEnvCfg  # noqa:F405

    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)

    if args_cli.test:
        env_cfg.scene.test = True

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.events.push_robot = None
    # env_cfg.domain_rand.events.reset_robot_joints = None
    env_cfg.domain_rand.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.domain_rand.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env_cfg.scene.max_episode_length_s = 40.0
    env_cfg.scene.num_envs = 10
    env_cfg.scene.env_spacing = 10
    # env_cfg.commands.ranges.lin_vel_x = (0.0, 0.0)
    # env_cfg.commands.ranges.lin_vel_y = (0.0, 0.0)
    # env_cfg.commands.ranges.heading = (0.0, 0.0)
    env_cfg.commands.rel_standing_envs = 0.0
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)

    # Hang: for wall push recovery task play
    env_cfg.scene.curri_wall_push_scale = 1

    # env_cfg.scene.terrain_generator = None
    # env_cfg.scene.terrain_type = "plane"

    if env_cfg.scene.terrain_generator is not None:
        env_cfg.scene.terrain_generator.num_rows = 5
        env_cfg.scene.terrain_generator.num_cols = 5
        env_cfg.scene.terrain_generator.curriculum = False
        env_cfg.scene.terrain_generator.difficulty_range = (0.4, 0.4)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)

    log_root_path = os.path.join("logs/g1", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    # Export metadata without requiring a training checkpoint.
    if args_cli.export_metadata_only:
        export_model_dir = os.path.join(log_root_path, "pre-trained", "exported")
        export_deployment_metadata(env, export_model_dir, args_cli.task)
        return

    log_root_path = os.path.join("logs/g1", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)

    print(f"[INFO] Loading policy from directory: {resume_path}")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)

    policy = runner.get_inference_policy(device=env.device)

    # Export policy.
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(runner.alg.policy, normalizer=runner.obs_normalizer, path=export_model_dir, filename="policy.onnx")

    # Export deployment metadata.
    export_deployment_metadata(env, export_model_dir, args_cli.task)

    if args_cli.export_only:
        return

    if not args_cli.headless:
        from humanoid_il.utils.keyboard import Keyboard

        keyboard = Keyboard(env)  # noqa:F841

    obs, _ = env.get_observations()

    # Evaluation tracking (similar to play_wm)
    total_reward = 0.0
    step_count = 0

    while simulation_app.is_running():

        with torch.inference_mode():
            actions = policy(obs)
            obs, reward, _, _ = env.step(actions)

            # Accumulate reward and optionally early-stop for evaluation
            if isinstance(reward, torch.Tensor):
                current_reward = reward.mean().item()
            else:
                # fallback if env returns numpy
                try:
                    current_reward = float(getattr(reward, "mean", lambda: reward)())
                except Exception:
                    current_reward = float(reward)
            total_reward += current_reward
            step_count += 1

            if args_cli.evaluate and step_count >= args_cli.eval_steps:
                print("Evaluation finished")
                break

    # Print final average reward if any steps were taken
    if step_count > 0:
        print(f"Average reward: {total_reward / step_count:.4f}")
        print(f"{total_reward / step_count:.6f}")


if __name__ == "__main__":
    play()
    os._exit(0)
    # simulation_app.close()

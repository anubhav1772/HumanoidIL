"""Minimal Isaac Lab 3.0 PhysX reference-conditioned G1 environment (M3.1)."""
from pathlib import Path

import numpy as np
import torch
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationContext
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from rsl_rl.env import VecEnv

from humanoid_il.assets.unitree.unitree import G1_CFG
from humanoid_il.motion.reference import load_reference, reorder, sha256
from humanoid_il.motion.playback import quaternion_order
from humanoid_il.motion.tracking import (TRACK_BODIES, observations, reference_targets, tracking_errors,
                                        tracking_reward, window_starts)


def tensor_view(value):
    return value.torch if hasattr(value, 'torch') else value


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg(color=(.15, .18, .22)))
    robot = G1_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
    contacts = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/.*', history_length=3, update_period=.005)
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=500.))


class G1TrackingEnv(VecEnv):
    def __init__(self, args):
        self.device = args.device
        self.num_envs = args.num_envs
        self.num_actions = 29
        self.physics_dt, self.decimation = .005, 4
        self.step_dt = self.physics_dt * self.decimation
        self.max_episode_length = args.episode_steps
        self.random_start = args.mode == 'train' or args.random_start
        self.cfg = dict(vars(args))
        self.cfg = {k: str(v) if isinstance(v, Path) else v for k, v in self.cfg.items()}
        self.scale = args.action_scale
        ref_path = args.motion / 'reference.npz'
        ref = load_reference(ref_path)
        if not np.isclose(float(ref['fps']), 1/self.step_dt):
            raise ValueError('M3.1 expects 50 Hz references; no implicit resampling')
        self.start = args.start_frame
        self.end = len(ref['joint_pos']) if args.end_frame is None else args.end_frame
        if self.end > len(ref['joint_pos']):
            raise ValueError('end-frame exceeds reference length')
        window_starts(self.start, self.end, self.max_episode_length, 1, 'cpu', random=False)
        with np.load(args.motion / 'skeletons.npz', allow_pickle=False) as s:
            body_names = s['robot_names'].tolist()
            body_pos = s['robot_pos_w'].copy()
            if (body_pos.shape != (len(ref['joint_pos']), len(body_names), 3) or not np.isfinite(body_pos).all()
                    or not np.isclose(float(s['robot_fps']), float(ref['fps']))):
                raise ValueError('Invalid robot FK skeleton or inconsistent reference sampling')
        self.reference_sha256 = sha256(ref_path)
        self.skeleton_sha256 = sha256(args.motion / 'skeletons.npz')
        span = np.ptp(ref['root_pos_w'][self.start:self.end, :2], axis=0)
        spacing = max(5., float(span.max()) * 2 + 3.)
        material = sim_utils.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=1., restitution=0.)
        self.sim = SimulationContext(sim_utils.SimulationCfg(device=self.device, dt=self.physics_dt,
                                     render_interval=self.decimation, physics=PhysxCfg(gpu_max_rigid_patch_count=10*2**15),
                                     physics_material=material, visualizer_cfgs=None))
        cfg = TrackingSceneCfg(num_envs=self.num_envs, env_spacing=spacing)
        cfg.ground.spawn.physics_material = material
        self.scene = InteractiveScene(cfg)
        self.sim.reset()
        self.robot = self.scene['robot']
        self.sensor = self.scene['contacts']
        self.data = self.robot.data
        self.names = list(self.data.joint_names)
        self.body_ids = [list(self.data.body_names).index(n) for n in TRACK_BODIES]
        self.foot_sensor_ids = [list(self.sensor.body_names).index(n) for n in TRACK_BODIES[1:3]]
        self.order = quaternion_order(tensor_view(self.data.root_link_quat_w)[0].detach().cpu().numpy())
        self.origins = tensor_view(self.scene.env_origins).clone()
        self.limits = tensor_view(self.data.joint_pos_limits).clone()
        def gpu(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)
        self.ref = dict(pos=gpu(ref['root_pos_w']), quat=gpu(ref['root_quat_wxyz']),
                        vel=gpu(np.concatenate((ref['root_lin_vel_w'], ref['root_ang_vel_w']), axis=1)),
                        joint_pos=gpu(reorder(ref['joint_pos'], ref['joint_names'], self.names)),
                        joint_vel=gpu(reorder(ref['joint_vel'], ref['joint_names'], self.names)),
                        bodies=gpu(body_pos[:, [body_names.index(n) for n in TRACK_BODIES]]))
        self.ref['quat'] = torch.nn.functional.normalize(self.ref['quat'], dim=-1)
        q = self.ref['joint_pos'][self.start:self.end]
        if ((q < self.limits[0, :, 0] - 1e-4) | (q > self.limits[0, :, 1] + 1e-4)).any():
            raise ValueError('Reference exceeds Isaac USD hard joint limits; inspect or select another segment')
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.index = self.episode_length_buf.clone()
        self.offset = torch.zeros(self.num_envs, 3, device=self.device)
        self.previous = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self.all_ids = torch.arange(self.num_envs, device=self.device)
        self.last_metrics = {}
        self.record_env = None
        self.recorded_env_id = None
        self.recorded_transition = None
        self.tracked_body_names = TRACK_BODIES
        self.physics_steps = 0
        self.reset()
        print(f'[tracking] {self.num_envs} envs, {self.end-self.start} frames, {self.max_episode_length} transitions, quaternion={self.order}', flush=True)

    def reference(self, index):
        result = {k: v[index] for k, v in self.ref.items()}
        result['pos'] = result['pos'] + self.offset
        result['bodies'] = result['bodies'] + self.offset[:, None, :]
        return result

    def state(self):
        q = tensor_view(self.data.root_link_quat_w)
        if self.order == 'xyzw':
            q = q[:, [3, 0, 1, 2]]
        return dict(pos=tensor_view(self.data.root_link_pos_w), quat=torch.nn.functional.normalize(q, dim=-1),
                    vel=tensor_view(self.data.root_link_vel_w), joint_pos=tensor_view(self.data.joint_pos),
                    joint_vel=tensor_view(self.data.joint_vel), bodies=tensor_view(self.data.body_link_pos_w)[:, self.body_ids])

    def reset(self, env_ids=None, start_frames=None):
        ids = self.all_ids if env_ids is None else env_ids
        if len(ids) == 0:
            return
        self.scene.reset(ids)
        if start_frames is None:
            start_frames = window_starts(self.start, self.end, self.max_episode_length, len(ids), self.device, self.random_start)
        elif (start_frames.shape != ids.shape or (start_frames < self.start).any()
              or (start_frames + self.max_episode_length >= self.end).any()):
            raise ValueError('Invalid explicit reference start frames')
        self.index[ids] = start_frames
        idx = self.index[ids]
        self.episode_length_buf[ids] = 0
        self.previous[ids] = 0
        self.offset[ids] = self.origins[ids]
        self.offset[ids, :2] -= self.ref['pos'][idx, :2]
        pos = self.ref['pos'][idx] + self.offset[ids]
        q = self.ref['quat'][idx]
        q = q[:, [1, 2, 3, 0]] if self.order == 'xyzw' else q
        self.robot.write_root_link_pose_to_sim_index(root_pose=torch.cat((pos, q), dim=-1), env_ids=ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=self.ref['vel'][idx], env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=self.ref['joint_pos'][idx], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=self.ref['joint_vel'][idx], env_ids=ids)
        self.robot.set_joint_position_target(self.ref['joint_pos'][idx], env_ids=ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        # Refresh articulation caches, not a physics integration step.
        self.robot.update(self.physics_dt)
        actual = self.state()
        expected = self.reference(self.index)
        for key, tol in [('pos', 1e-3), ('joint_pos', 1e-3), ('joint_vel', 1e-2), ('vel', 1e-2), ('bodies', 2e-3)]:
            error = (actual[key][ids] - expected[key][ids]).abs().max().item()
            if not np.isfinite(error) or error > tol:
                raise RuntimeError(f'RSI readback {key}: {error:.6g} exceeds {tol}; inspect Isaac API/model before training')
        dot = (actual['quat'][ids] * expected['quat'][ids]).sum(-1).abs()
        if not torch.isfinite(dot).all() or (dot < 1-1e-5).any():
            raise RuntimeError('RSI quaternion readback mismatch')
        if env_ids is None:
            return self.get_observations()

    def get_observations(self):
        next_idx = (self.index + 1).clamp(max=self.end-1)
        remaining = 1. - self.episode_length_buf.float() / self.max_episode_length
        obs = observations(self.state(), self.reference(self.index), self.reference(next_idx), self.previous, remaining)
        if not torch.isfinite(obs).all():
            raise RuntimeError('Nonfinite tracking observations')
        return obs, {'observations': {'critic': obs}}

    def step(self, actions):
        if not torch.isfinite(actions).all():
            raise RuntimeError('Nonfinite actions')
        raw_actions = actions
        actions = actions.clamp(-1, 1)
        next_idx = self.index + 1
        target = self.reference(next_idx)
        commands = reference_targets(target['joint_pos'], actions, self.scale, self.limits)
        self.robot.set_joint_position_target(commands)
        for _ in range(self.decimation):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)
            self.physics_steps += 1
        self.index = next_idx
        self.episode_length_buf += 1
        state = self.state()
        errors = tracking_errors(state, target)
        if not all(torch.isfinite(x).all() for x in errors.values()):
            raise RuntimeError('Nonfinite simulated tracking error')
        failed = ((state['pos'][:, 2] - self.origins[:, 2] < .40) | (errors['root_pos'] > .65**2) |
                  (errors['root_rot'] > 1.2**2))
        completed = (self.episode_length_buf >= self.max_episode_length) & ~failed
        done = failed | completed
        reward, terms = tracking_reward(errors, actions, self.previous, failed)
        # Net contact force includes any contacts on the foot links, not exclusively ground.
        force = tensor_view(self.sensor.data.net_forces_w_history)[:, :, self.foot_sensor_ids]
        foot_loaded = force.norm(dim=-1).amax(dim=1) > 5.
        metrics = {f'{k}_error': v.sqrt() for k, v in errors.items()}
        metrics.update(left_foot_force_indicator=foot_loaded[:, 0].float(), right_foot_force_indicator=foot_loaded[:, 1].float(),
                       reward=reward, failed=failed.float(), completed=completed.float())
        self.last_metrics = metrics
        # Optional observer: actual terminal state is still available here.
        diagnostic_hook = getattr(self, '_pre_reset_diagnostics', None)
        if diagnostic_hook is not None:
            diagnostic_hook(actions, commands, state, target, foot_loaded)
        if self.record_env is not None:
            from humanoid_il.motion.tracking_record import transition_snapshot
            self.recorded_transition = transition_snapshot(self, self.record_env, state, target, raw_actions, actions, commands, force, metrics)
        self.previous.copy_(actions)
        # Finite horizon is part of the task (remaining time observed), no time-out bootstrapping.
        ids = done.nonzero(as_tuple=False).flatten()
        self.reset(ids)
        obs, extras = self.get_observations()
        extras['time_outs'] = torch.zeros_like(done)
        extras['log'] = {f'Tracking/{k}': v.mean() for k, v in metrics.items()}
        extras['metrics'] = metrics  # pre-reset, per-env
        return obs, reward, done, extras

    def evaluate(self):
        return {}  # runner already logs each transition's metrics

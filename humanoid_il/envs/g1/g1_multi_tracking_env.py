"""M3.2.2: per-environment motion sampling on the existing G1 tracking physics."""
from pathlib import Path

import numpy as np
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
import isaaclab.sim as sim_utils
from isaaclab_physx.physics import PhysxCfg

from humanoid_il.envs.g1.g1_tracking_env import G1TrackingEnv, TrackingSceneCfg, tensor_view
from humanoid_il.motion.motion_library import MotionLibrary
from humanoid_il.motion.multi_motion_state import MultiMotionState
from humanoid_il.motion.playback import quaternion_order
from humanoid_il.motion.tracking import TRACK_BODIES, observations


class G1MultiTrackingEnv(G1TrackingEnv):
    """Same 214 observations, 29 actions, physical step and reward as M3.1.

    Separate initializer avoids changing the validated single-clip environment.
    Periodic video/recording and PPO CLI integration are subsequent milestones.
    """

    def __init__(self, args):
        self.device, self.num_envs, self.num_actions = args.device, args.num_envs, 29
        self.physics_dt, self.decimation = .005, 4
        self.step_dt = self.physics_dt * self.decimation
        self.max_episode_length = args.episode_steps
        self.scale = args.action_scale
        self.cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        self.library = MotionLibrary(args.manifest, device=self.device, episode_steps=self.max_episode_length)
        spacing = max(5., self.library.max_xy_span * 2 + 3.)
        material = sim_utils.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=1., restitution=0.)
        self.sim = SimulationContext(sim_utils.SimulationCfg(device=self.device, dt=self.physics_dt,
                                     render_interval=self.decimation, physics=PhysxCfg(gpu_max_rigid_patch_count=10*2**15),
                                     physics_material=material, visualizer_cfgs=None))
        cfg = TrackingSceneCfg(num_envs=self.num_envs, env_spacing=spacing)
        cfg.ground.spawn.physics_material = material
        self.scene = InteractiveScene(cfg)
        self.sim.reset()
        self.robot, self.sensor = self.scene['robot'], self.scene['contacts']
        self.data = self.robot.data
        self.names = list(self.data.joint_names)
        self.body_ids = [list(self.data.body_names).index(n) for n in TRACK_BODIES]
        self.foot_sensor_ids = [list(self.sensor.body_names).index(n) for n in TRACK_BODIES[1:3]]
        self.order = quaternion_order(tensor_view(self.data.root_link_quat_w)[0].detach().cpu().numpy())
        self.origins = tensor_view(self.scene.env_origins).clone()
        self.limits = tensor_view(self.data.joint_pos_limits).clone()
        # Library first uses the first clip's order; align to the actual articulation once.
        names = self.library.joint_names
        if len(self.names) != 29 or len(set(self.names)) != 29 or set(self.names) != set(names):
            raise ValueError('Motion library / articulation joint names mismatch')
        if tuple(self.names) != names:
            order = [names.index(n) for n in self.names]
            for key in ('joint_pos', 'joint_vel'):
                self.library.data[key] = self.library.data[key][:, order].contiguous()
            self.library.joint_names = tuple(self.names)
        self.library.validate_joint_limits(self.limits[0])
        self.cursor = MultiMotionState(self.library, self.origins)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.previous = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self.all_ids = torch.arange(self.num_envs, device=self.device)
        self.last_metrics = {}
        self.record_env = self.recorded_env_id = self.recorded_transition = None
        self.tracked_body_names = TRACK_BODIES
        self.physics_steps = 0
        self.reset()
        print(f'[multi-tracking] {self.num_envs} envs, {self.library.num_motions} motions, '
              f'{self.max_episode_length} transitions, quaternion={self.order}; RSI validated', flush=True)

    @property
    def motion_ids(self):
        return self.cursor.motion_ids

    @property
    def frame_ids(self):
        return self.cursor.frame_ids

    @property
    def start_frames(self):
        return self.cursor.start_frames

    @property
    def index(self):
        return self.cursor.frame_ids

    @index.setter
    def index(self, value):
        # M3.1 step advances self.index after integrating physics.
        self.cursor.frame_ids.copy_(value)

    @property
    def offset(self):
        return self.cursor.offset

    def reference(self, index):
        return self.cursor.reference(index)

    def reset(self, env_ids=None, start_frames=None, motion_ids=None):
        ids = self.all_ids if env_ids is None else env_ids
        if len(ids) == 0:
            return
        expected = self.cursor.reset(ids, motion_ids, start_frames)
        self.scene.reset(ids)
        self.episode_length_buf[ids] = 0
        self.previous[ids] = 0
        q = expected['quat']
        q = q[:, [1, 2, 3, 0]] if self.order == 'xyzw' else q
        self.robot.write_root_link_pose_to_sim_index(root_pose=torch.cat((expected['pos'], q), dim=-1), env_ids=ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=expected['vel'], env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=expected['joint_pos'], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=expected['joint_vel'], env_ids=ids)
        self.robot.set_joint_position_target(expected['joint_pos'], env_ids=ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.robot.update(self.physics_dt)
        actual = self.state()
        for key, tol in [('pos', 1e-3), ('joint_pos', 1e-3), ('joint_vel', 1e-2), ('vel', 1e-2), ('bodies', 2e-3)]:
            error = (actual[key][ids] - expected[key]).abs().max().item()
            if not np.isfinite(error) or error > tol:
                raise RuntimeError(f'Multi-motion RSI readback {key}: {error:.6g} exceeds {tol}')
        dot = (actual['quat'][ids] * expected['quat']).sum(-1).abs()
        if not torch.isfinite(dot).all() or (dot < 1-1e-5).any():
            raise RuntimeError('Multi-motion RSI quaternion readback mismatch')
        if env_ids is None:
            return self.get_observations()

    def get_observations(self):
        next_idx = self.cursor.next_observation_frames()
        remaining = 1. - self.episode_length_buf.float() / self.max_episode_length
        obs = observations(self.state(), self.reference(self.index), self.reference(next_idx), self.previous, remaining)
        if not torch.isfinite(obs).all():
            raise RuntimeError('Nonfinite multi-motion observations')
        return obs, {'observations': {'critic': obs}}

    def step(self, actions):
        if self.record_env is not None:
            raise NotImplementedError('Multi-motion recording is scheduled for M3.2.4')
        # Capture episode identity BEFORE super().step() may auto-reset done robots.
        motion_ids = self.motion_ids.clone()
        start_frames = self.start_frames.clone()
        frame_ids = self.frame_ids + 1
        obs, reward, done, extras = super().step(actions)
        extras.update(motion_ids=motion_ids, start_frames=start_frames, frame_ids=frame_ids)
        return obs, reward, done, extras

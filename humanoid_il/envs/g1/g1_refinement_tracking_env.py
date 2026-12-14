"""Opt-in sampling and termination diagnostics without replacing tracking physics."""
import torch

from humanoid_il.envs.g1.g1_multi_tracking_env import G1MultiTrackingEnv
from humanoid_il.envs.g1.g1_tracking_env import tensor_view


class G1RefinementTrackingEnv(G1MultiTrackingEnv):
    def __init__(self, args):
        self.sampler = None
        self.training_envs = args.num_envs
        self._capture_terminal = False
        self.smoothness_enabled = getattr(args, "smoothness_diagnostics", False)
        self._smooth_previous_previous = None
        super().__init__(args)
        if self.smoothness_enabled:
            self._smooth_previous_previous = torch.zeros_like(self.previous)
            self._smooth_previous_loaded = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)

    def reset(self, env_ids=None, start_frames=None, motion_ids=None):
        ids = self.all_ids if env_ids is None else env_ids
        if self._capture_terminal and len(ids):
            # Parent step calls reset only after computing pre-reset failure metrics.
            height = tensor_view(self.data.root_link_pos_w)[ids, 2] - self.origins[ids, 2]
            self._terminal_height[ids] = height < .40
        if self.sampler is not None and len(ids) and start_frames is None and motion_ids is None:
            # Explicit evaluation/reset assignments bypass the adaptive sampler.
            # Idle video robot gets independent uniform assignments, never updates the EMA.
            train = ids < self.training_envs
            motion_ids = torch.empty_like(ids)
            start_frames = torch.empty_like(ids)
            n_train = int(train.sum().item())
            if n_train:
                motion_ids[train], start_frames[train] = self.sampler.sample(n_train)
            if n_train < len(ids):
                motion_ids[~train], start_frames[~train] = self.library.sample_windows(len(ids)-n_train)
        result = super().reset(env_ids, start_frames, motion_ids)
        if self._smooth_previous_previous is not None:
            self._smooth_previous_previous[ids] = 0
            self._smooth_previous_loaded[ids] = False
        return result

    def _pre_reset_diagnostics(self, actions, commands, state, target, foot_loaded):
        if not self.smoothness_enabled:
            return
        from humanoid_il.motion.smoothness import smoothness_metrics
        old = self._smooth_before
        values, valid = smoothness_metrics(self.step_dt, old['age'], actions, old['previous'],
                                          self._smooth_previous_previous, commands, old['command'],
                                          state['joint_vel'], old['qvel'], target['joint_vel'], old['ref_qvel'],
                                          target['joint_pos'], old['ref_q'])
        # Loaded ankle-link displacement proxy, not contact-point slip or exclusive ground force.
        speed = (state['bodies'][:, 1:3, :2]-old['ankle_xy']).norm(dim=-1)/self.step_dt
        for i, side in enumerate(('left', 'right')):
            key = f'{side}_loaded_ankle_xy_speed'
            values[key] = speed[:, i]
            valid[key] = (old['age'] >= 1) & self._smooth_previous_loaded[:, i] & foot_loaded[:, i]
        self._smooth_previous_previous.copy_(old['previous'])
        self._smooth_previous_loaded.copy_(foot_loaded)
        self._smooth_result = values, valid

    def step(self, actions):
        if self.smoothness_enabled:
            from humanoid_il.motion.tracking import reference_targets
            old_ref = self.reference(self.index)
            old_state = self.state()
            self._smooth_before = dict(age=self.episode_length_buf.clone(), previous=self.previous.clone(),
                                       qvel=old_state['joint_vel'].clone(), ref_qvel=old_ref['joint_vel'].clone(),
                                       ref_q=old_ref['joint_pos'].clone(), ankle_xy=old_state['bodies'][:, 1:3, :2].clone(),
                                       command=reference_targets(old_ref['joint_pos'], self.previous, self.scale, self.limits))
            self._smooth_result = None
        self._terminal_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._capture_terminal = True
        try:
            obs, reward, done, extras = super().step(actions)
        finally:
            self._capture_terminal = False
        metrics = extras['metrics']
        failed = metrics['failed'].bool()
        # Cause flags overlap, matching the existing OR termination condition.
        metrics.update(termination_root_height=(failed & self._terminal_height).float(),
                       termination_root_position=(failed & (metrics['root_pos_error'] > .65)).float(),
                       termination_root_orientation=(failed & (metrics['root_rot_error'] > 1.2)).float())
        if self.smoothness_enabled:
            if self._smooth_result is None:
                raise RuntimeError("Missing pre-reset smoothness snapshot")
            extras['smoothness'], extras['smoothness_valid'] = self._smooth_result
            self._smooth_before = self._smooth_result = None
        return obs, reward, done, extras

"""GPU-friendly single-clip tracking math. Quaternion convention: wxyz."""

import torch


TRACK_BODIES = ('torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link',
                'left_wrist_roll_link', 'right_wrist_roll_link')


def quat_apply(q, v):
    """Unit quaternion rotation; q and v may have broadcastable leading dimensions."""
    xyz = q[..., 1:].expand_as(v)
    uv = torch.cross(xyz, v, dim=-1)
    return v + 2 * (q[..., :1] * uv + torch.cross(xyz, uv, dim=-1))


def quat_inv_apply(q, v):
    return quat_apply(torch.cat((q[..., :1], -q[..., 1:]), dim=-1), v)


def orientation_error(q, target):
    """Shortest SO(3) angle in radians, invariant to quaternion sign."""
    dot = (q * target).sum(-1).abs().clamp(0, 1)
    return 2 * torch.acos(dot)


def relative_bodies(pos, quat, bodies):
    return quat_inv_apply(quat[:, None, :], bodies - pos[:, None, :])


def window_starts(start, end, steps, count, device, random=True):
    """end exclusive. A K-transition episode uses K+1 reference states."""
    if start < 0 or steps < 1 or end - start < steps + 1 or count < 1:
        raise ValueError('Window must contain at least episode_steps + 1 frames')
    last = end - steps - 1
    if random:
        return torch.randint(start, last + 1, (count,), device=device)
    return torch.linspace(start, last, count, device=device).round().long()


def reference_targets(ref_q, actions, scale, limits):
    return (ref_q + scale * actions.clamp(-1, 1)).clamp(limits[..., 0], limits[..., 1])


def tracking_errors(state, ref):
    """Physical units, per environment; body error in each actor's own pelvis frame."""
    return dict(joint_pos=(state['joint_pos'] - ref['joint_pos']).square().mean(-1),
                joint_vel=(state['joint_vel'] - ref['joint_vel']).square().mean(-1),
                root_pos=(state['pos'] - ref['pos']).square().sum(-1),
                root_rot=orientation_error(state['quat'], ref['quat']).square(),
                root_lin=(state['vel'][:, :3] - ref['vel'][:, :3]).square().sum(-1),
                root_ang=(state['vel'][:, 3:] - ref['vel'][:, 3:]).square().sum(-1),
                body_pos=(relative_bodies(state['pos'], state['quat'], state['bodies']) -
                          relative_bodies(ref['pos'], ref['quat'], ref['bodies'])).square().sum(-1).mean(-1))


# (weight, standardizing error scale in SI units); hypotheses, not tuned results.
REWARD_SPECS = dict(joint_pos=(1.5, .35), joint_vel=(.3, 4.), root_pos=(.8, .25),
                    root_rot=(.8, .5), root_lin=(.5, .6), root_ang=(.3, 2.), body_pos=(1.5, .15))


def tracking_reward(errors, actions, previous, failed):
    terms = {k: w * torch.exp(-errors[k] / sigma**2) for k, (w, sigma) in REWARD_SPECS.items()}
    terms['action_rate'] = -.05 * (actions - previous).square().mean(-1)
    terms['residual'] = -.02 * actions.square().mean(-1)
    terms['failure'] = -2. * failed.float()
    return sum(terms.values()), terms


def observations(state, current, target, previous, remaining):
    """Fully observed simulation teacher. Root displacement and velocities in pelvis frame."""
    q = state['quat']
    gravity = torch.zeros_like(state['pos'])
    gravity[:, 2] = -1
    # Target orientation via target axes in actual base coordinates, sign invariant.
    axes = torch.eye(3, device=q.device, dtype=q.dtype)[:2].expand(len(q), -1, -1)
    target_axes = quat_inv_apply(q[:, None], quat_apply(target['quat'][:, None], axes)).flatten(1)
    return torch.cat((quat_inv_apply(q, gravity), quat_inv_apply(q, state['vel'][:, :3]),
                      .25 * quat_inv_apply(q, state['vel'][:, 3:]), state['joint_pos'],
                      .1 * state['joint_vel'], previous, current['joint_pos'] - state['joint_pos'],
                      target['joint_pos'], .1 * target['joint_vel'],
                      quat_inv_apply(q, target['pos'] - state['pos']), target_axes,
                      quat_inv_apply(q, target['vel'][:, :3]), .25 * quat_inv_apply(q, target['vel'][:, 3:]),
                      relative_bodies(target['pos'], target['quat'], target['bodies']).flatten(1),
                      remaining[:, None]), dim=-1)


class TrackingRunConfig(dict):
    """Dictionary with the to_dict interface expected by the vendored W&B writer."""

    def to_dict(self):
        return dict(self)


def ppo_config(logger='tensorboard', wandb_project='HumanoidIL-MotionTracking'):
    """Explicit config for HumanoidIL's vendored RSL-RL runner, not upstream v3 API."""
    if logger not in ('tensorboard', 'wandb') or not wandb_project.strip():
        raise ValueError('Invalid logger or empty W&B project')
    return dict(num_steps_per_env=24, save_interval=100, empirical_normalization=False, logger=logger,
                wandb_project=wandb_project,
                policy=dict(class_name='ActorCritic', actor_hidden_dims=[256, 256, 128],
                            critic_hidden_dims=[256, 256, 128], activation='elu', init_noise_std=.5, noise_std_type='log'),
                algorithm=dict(class_name='PPO', value_loss_coef=1., use_clipped_value_loss=True,
                               clip_param=.2, entropy_coef=.005, num_learning_epochs=5, num_mini_batches=4,
                               learning_rate=3e-4, schedule='adaptive', gamma=.99, lam=.95, desired_kl=.01,
                               max_grad_norm=1., normalize_advantage_per_mini_batch=False, rnd_cfg=None, symmetry_cfg=None))

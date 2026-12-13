"""Render a recorded Isaac Lab physical rollout next to its kinematic reference in MuJoCo."""
import argparse
import tempfile
from pathlib import Path

import numpy as np


def load_rollout(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = len(d['frame'])
    if n < 2 or not np.all(np.diff(d['frame']) == 1) or not np.isfinite(float(d['fps'])) or float(d['fps']) <= 0:
        raise ValueError('Invalid recording timeline')
    if len(set(d['joint_names'].tolist())) != 29 or d['joint_names'].shape != (29,):
        raise ValueError('Expected 29 unique joint names')
    for label in ('actual', 'reference'):
        for key, width in [('pos', 3), ('quat', 4), ('joint_pos', 29), ('joint_vel', 29), ('vel', 6)]:
            x = d[f'{label}_{key}']
            if x.shape != (n, width) or not np.isfinite(x).all():
                raise ValueError(f'Invalid {label}_{key}')
        if not np.allclose(np.linalg.norm(d[f'{label}_quat'], axis=1), 1., atol=1e-4):
            raise ValueError('Nonunit quaternion')
    for key, shape in [('action', (n-1, 29)), ('raw_action', (n-1, 29)), ('command', (n-1, 29)), ('foot_force_peak', (n-1, 2)), ('failed', (n-1,)), ('completed', (n-1,))]:
        if d[key].shape != shape or not np.isfinite(d[key]).all():
            raise ValueError(f'Invalid {key}')
    if np.any(d['failed'][:-1]) or np.any(d['completed'][:-1]) or (d['failed'][-1] and d['completed'][-1]):
        raise ValueError('Recording crosses a terminal transition')
    return d


def render_indices(n, source_fps, fps):
    # Include the terminal pose even when the downsample grid skips it.
    ix = np.arange(0, (n-1)/source_fps + 1e-9, 1/fps)
    ix = np.unique(np.minimum(np.rint(ix*source_fps).astype(int), n-1))
    return np.unique(np.append(ix, n-1))


def compose(left, right, d, i, label):
    from PIL import Image, ImageDraw, ImageFont
    h, w = left.shape[:2]
    canvas = Image.new('RGB', (2*w, h+96), '#111923')
    canvas.paste(Image.fromarray(left), (0, 42))
    canvas.paste(Image.fromarray(right), (w, 42))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 17)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 10), 'GMR reference | kinematic', font=font, fill='white')
    draw.text((w+12, 10), f'{label} | Isaac Lab physics', font=font, fill='white')
    draw.line((w, 42, w, h+42), fill='#536375', width=2)
    e = np.sqrt(np.mean((d['actual_joint_pos'][i]-d['reference_joint_pos'][i])**2))
    p = np.linalg.norm(d['actual_pos'][i]-d['reference_pos'][i])
    status = 'FAILED' if i == len(d['frame'])-1 and d['failed'][-1] else ('COMPLETED' if i == len(d['frame'])-1 and d['completed'][-1] else 'tracking')
    draw.text((12, h+49), f't={i/float(d["fps"]):.2f}s | frame {d["frame"][i]} | joint RMSE {e:.3f} rad | root error {p:.3f} m | {status}', font=font, fill='white')
    if i:
        draw.text((12, h+72), f'Foot net-force peaks L/R: {d["foot_force_peak"][i-1,0]:.1f} / {d["foot_force_peak"][i-1,1]:.1f} N', font=font, fill='#b5c6d6')
    return np.asarray(canvas)


def render(d, model_path, output, fps, label):
    import mujoco as mj
    import imageio.v2 as imageio
    from humanoid_il.scripts.motion.play_mujoco import configuration_sequence
    model = mj.MjModel.from_xml_path(str(model_path.resolve()))
    data = mj.MjData(model)
    def sequence(prefix):
        return configuration_sequence(dict(root_pos_w=d[f'{prefix}_pos'], root_quat_wxyz=d[f'{prefix}_quat'], joint_pos=d[f'{prefix}_joint_pos'], joint_names=d['joint_names']), model, mj)[0]
    ref, actual = sequence('reference'), sequence('actual')
    w, h = 640, 624
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
    model.vis.global_.offheight = max(model.vis.global_.offheight, h)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 135, -15
    # Same reference-following camera for both panels: preserve actual global drift.
    cam.distance = max(2.8, 2.8+2*float(np.linalg.norm(d['actual_pos']-d['reference_pos'], axis=1).max()))
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp)/'comparison.mp4'
        with mj.Renderer(model, height=h, width=w) as renderer, imageio.get_writer(str(partial), fps=fps, codec='libx264', pixelformat='yuv420p', macro_block_size=1) as writer:
            for i in render_indices(len(ref), float(d['fps']), fps):
                cam.lookat[:] = (*d['reference_pos'][i, :2], .8)
                panels = []
                for qpos in (ref, actual):
                    data.qpos[:] = qpos[i]
                    data.qvel[:] = 0
                    mj.mj_fwdPosition(model, data)
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    panels.append(renderer.render().copy())
                writer.append_data(compose(*panels, d, i, label))
        if output.exists():
            raise FileExistsError(output)
        partial.replace(output)


def plot(d, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(d['frame']))/float(d['fps'])
    names = d['joint_names'].tolist()
    fig, axes = plt.subplots(6, 5, figsize=(17, 14), sharex=True)
    for j, ax in enumerate(axes.flat):
        if j >= len(names):
            ax.axis('off')
            continue
        ax.plot(t, d['reference_joint_pos'][:,j], label='Reference')
        ax.plot(t, d['actual_joint_pos'][:,j], label='Actual')
        ax.plot(t[1:], d['command'][:,j], '--', alpha=.55, label='Command')
        ax.set_title(names[j].replace('_joint',''), fontsize=8)
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel('Time (s)'); fig.supylabel('Joint position (rad)'); fig.tight_layout(); fig.savefig(output/'joint_tracking.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,5))
    for label in ('reference', 'actual'):
        p = d[f'{label}_pos']; ax.plot(p[:,0], p[:,1], label=label)
        ax.scatter(p[0,0], p[0,1], marker='o'); ax.scatter(p[-1,0], p[-1,1], marker='x')
    ax.set(xlabel='World X (m)', ylabel='World Y (m)', title='Root trajectory (common origin)'); ax.axis('equal'); ax.legend(); fig.tight_layout(); fig.savefig(output/'root_tracking.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4)); ax.plot(t[1:], d['foot_force_peak']); ax.legend(['Left','Right']); ax.set(xlabel='Time (s)', ylabel='Peak net contact force (N)'); fig.tight_layout(); fig.savefig(output/'contact_forces.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8,6), sharex=True)
    axes[0].plot(t[1:], np.sqrt(np.mean((d['command']-d['reference_joint_pos'][1:])**2, axis=1)))
    axes[0].set_ylabel('Command correction RMS (rad)')
    axes[1].plot(t[1:], (np.abs(d['raw_action'])>=1).mean(axis=1))
    axes[1].set(ylabel='Action at/above clip bound', xlabel='Time (s)', ylim=(-.02,1.02))
    fig.tight_layout(); fig.savefig(output/'residual_actions.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(8,8), sharex=True)
    for ax,k,unit in zip(axes, ('joint_pos_error','root_pos_error','body_pos_error'), ('rad','m','m')):
        ax.plot(t[1:],d[k]); ax.set_ylabel(f'{k} ({unit})')
    axes[-1].set_xlabel('Time (s)'); fig.tight_layout(); fig.savefig(output/'tracking_errors.png', dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollout', type=Path, required=True)
    p.add_argument('--model', type=Path, help='Original GMR G1 MJCF (required for video)')
    p.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--label', default='PPO')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plots-only', action='store_true')
    mode.add_argument('--video-only', action='store_true')
    args = p.parse_args()
    if args.fps < 1 or (not args.plots_only and (args.model is None or not args.model.is_file())):
        p.error('Positive fps and existing model required for video')
    d = load_rollout(args.rollout)
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.video_only:
        plot(d, args.output)
    if not args.plots_only:
        render(d, args.model, args.output/'comparison.mp4', args.fps, args.label)
    print(f'Saved tracking plots and requested video to {args.output}')


if __name__ == '__main__':
    main()

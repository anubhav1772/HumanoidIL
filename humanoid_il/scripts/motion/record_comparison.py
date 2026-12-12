"""Record synchronized original human skeleton and retargeted G1 mesh (kinematic only)."""
import argparse
import math
import tempfile
from pathlib import Path

import numpy as np

from humanoid_il.motion.reference import load_reference
from humanoid_il.scripts.motion.play_mujoco import configuration_sequence


def frame_indices(n, fps, output_fps, speed=1.0):
    """Use the reference clock; the human panel samples the same selected timestamps."""
    if n < 2 or not all(math.isfinite(x) and x > 0 for x in (fps, output_fps, speed)):
        raise ValueError('Invalid timing')
    count = max(1, math.ceil(n * output_fps / (fps * speed) - 1e-10))
    return np.minimum(np.floor(np.arange(count) * fps * speed / output_fps + 0.5).astype(int), n-1)


def human_at(pos, fps, t):
    u = float(np.clip(t * fps, 0, len(pos)-1))
    i = int(u)
    j = min(i+1, len(pos)-1)
    return pos[i] * (1-(u-i)) + pos[j] * (u-i)


def load_skeleton(path, n, fps):
    with np.load(path, allow_pickle=False) as archive:
        p, parents, hf = archive['human_pos_w'], archive['human_parents'], float(archive['human_fps'])
        names, expected = archive['robot_names'].tolist(), archive['robot_pos_w']
        rf = float(archive['robot_fps'])
    if p.ndim != 3 or p.shape[-1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Invalid human positions')
    if parents.shape != (p.shape[1],) or parents.dtype.kind not in 'iu' or parents[0] != -1 or any(v < 0 or v >= i for i, v in enumerate(parents[1:], 1)):
        raise ValueError('Invalid human hierarchy (expected single root)')
    if not math.isfinite(hf) or hf <= 0 or not np.isclose(rf, fps) or expected.shape != (n, len(names), 3) or not np.isfinite(expected).all() or len(names) != len(set(names)) or not names:
        raise ValueError('Invalid skeleton/reference alignment')
    if (n-1)/fps > (len(p)-1)/hf + 1e-6:
        raise ValueError('Human skeleton ends before reference')
    return p, parents, hf, names, expected


def make_skeleton_panel(pos, parents, width, height, azimuth=135, elevation=-15):
    """A reusable Agg canvas, with independent pelvis-following XY and absolute Z."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(width/100, height/100), dpi=100, facecolor='#18212c')
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96], projection='3d', facecolor='#18212c')
    relative = pos[:, :, :2] - pos[:, :1, :2]
    radius = max(0.85, float(np.abs(relative).max()) * 1.15)
    lo = min(0., float(pos[:, :, 2].min())) - .05
    hi = max(1.8, float(pos[:, :, 2].max()) + .12)
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=(lo, hi))
    ax.set_box_aspect((2*radius, 2*radius, hi-lo))
    ax.view_init(elev=-elevation, azim=azimuth)
    ax.set_axis_off()
    grid = np.linspace(-radius, radius, 9)
    for a in grid:
        ax.plot([-radius, radius], [a, a], [0, 0], color='#344556', linewidth=.7)
        ax.plot([a, a], [-radius, radius], [0, 0], color='#344556', linewidth=.7)
    bones = [(i, int(parent), ax.plot([], [], [], color='#69d6da', linewidth=3, marker='o', markersize=4, markerfacecolor='#d5f5f4', markeredgewidth=0)[0]) for i, parent in enumerate(parents) if parent >= 0]
    def render(frame):
        local = frame.copy()
        local[:, :2] -= local[0, :2]
        for i, parent, line in bones:
            line.set_data_3d(*local[[parent, i]].T)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return render


def compose(human, robot, timestamp, label):
    from PIL import Image, ImageDraw, ImageFont
    h, w = human.shape[:2]
    if human.shape != robot.shape or human.shape != (h, w, 3):
        raise ValueError('Panel dimensions must match')
    canvas = Image.new('RGB', (2*w, h+96), '#111923')
    canvas.paste(Image.fromarray(human), (0, 48))
    canvas.paste(Image.fromarray(robot), (w, 48))
    draw = ImageDraw.Draw(canvas)
    try:
        heading = ImageFont.truetype('DejaVuSans-Bold.ttf', max(14, min(22, w//24)))
        small = ImageFont.truetype('DejaVuSans.ttf', max(12, min(17, w//32)))
    except OSError:
        heading = small = ImageFont.load_default()
    draw.text((16, 13), 'Human motion capture', font=heading, fill='#e5edf4')
    draw.text((w+16, 13), 'Unitree G1 | GMR retargeting', font=heading, fill='#e5edf4')
    draw.line((w, 48, w, h+48), fill='#455466', width=2)
    draw.text((16, h+61), f'{label}  |  Reference t = {timestamp:.2f} s  |  Kinematic playback', font=small, fill='#b5c6d6')
    return np.asarray(canvas)


def record(args):
    import imageio.v2 as imageio
    import mujoco as mj

    path = args.motion/'reference.npz' if args.motion.is_dir() else args.motion
    ref = load_reference(path)
    fps = float(ref['fps'])
    p, parents, human_fps, names, expected = load_skeleton(path.parent/'skeletons.npz', len(ref['joint_pos']), fps)
    model = mj.MjModel.from_xml_path(str(args.model.resolve()))
    data = mj.MjData(model)
    qpos, root = configuration_sequence(ref, model, mj)
    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) for name in names]
    if -1 in ids:
        raise ValueError('Use original GMR model: missing saved FK bodies')
    indices = frame_indices(len(qpos), fps, args.fps, args.speed)
    width, height = args.width//2, args.height-96
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor')
    if floor >= 0:
        material = int(model.geom_matid[floor])
        if material >= 0:
            model.mat_rgba[material, :3] = (.25, .29, .34)
        else:
            model.geom_rgba[floor, :3] = (.25, .29, .34)
    model.vis.headlight.ambient[:] = (.3, .3, .3)
    model.vis.headlight.diffuse[:] = (.65, .65, .65)
    model.vis.headlight.specular[:] = (.2, .2, .2)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = args.camera_distance, 135, -15
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    # Preserve the model default geometry visibility groups.
    human_panel = make_skeleton_panel(p, parents, width, height, cam.azimuth, cam.elevation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    max_error = 0.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        partial = Path(tmp)/'comparison.mp4'
        with mj.Renderer(model, height=height, width=width) as renderer:
            with imageio.get_writer(str(partial), fps=args.fps, codec='libx264', pixelformat='yuv420p', macro_block_size=1) as writer:
                for k, i in enumerate(indices):
                    t = i/fps
                    data.qpos[:] = qpos[i]
                    data.qvel[:] = 0
                    mj.mj_forward(model, data)
                    error = float(np.linalg.norm(data.xpos[ids]-expected[i], axis=-1).max())
                    max_error = max(max_error, error)
                    if not math.isfinite(error) or error > 1e-4:
                        raise ValueError(f'FK mismatch at frame {i}: {error:.6g} m')
                    cam.lookat[:] = (qpos[i, root], qpos[i, root+1], .85)
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    robot = renderer.render()
                    human = human_panel(human_at(p, human_fps, t))
                    writer.append_data(compose(human, robot, t, args.label))
                    if k % 100 == 0:
                        print(f'Rendering {k+1}/{len(indices)}', flush=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        partial.replace(args.output)
    print(f'Saved {len(indices)} frames at {args.fps:g} FPS; sampled FK max {max_error:.6g} m: {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=25)
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--camera-distance', type=float, default=2.8)
    parser.add_argument('--label', default='HumanoidIL | M2')
    args = parser.parse_args()
    if not args.model.is_file() or args.output.suffix.lower() != '.mp4' or args.output.exists():
        parser.error('Expected existing MJCF and fresh .mp4 output')
    if args.width < 640 or args.width % 4 or args.height < 360 or args.height % 2 or args.fps < 1:
        parser.error('Width >=640 and divisible by 4; even height >=360; positive FPS required')
    if not all(math.isfinite(x) and x > 0 for x in (args.speed, args.camera_distance)):
        parser.error('Speed and camera distance must be finite and positive')
    record(args)


if __name__ == '__main__':
    main()

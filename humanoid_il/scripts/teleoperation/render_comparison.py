"""Render synchronized recovered human skeleton and G1 IK clips to an MP4."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from humanoid_il.teleoperation.pose import CONNECTIONS


def load_clip(path, names, stamps):
    with np.load(path, allow_pickle=False) as d:
        q, t, source = d['qpos'], d['time_s'], d['source_frame']
        actual, clip_stamps = list(d['joint_names']), d['timestamp_ns']
    if t.ndim != 1 or len(t) < 2 or q.shape != (len(t), 36) or actual != names:
        raise ValueError(f'Incompatible clip/model: {path}')
    if not np.isfinite(q).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f'Invalid trajectory: {path}')
    if not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-4):
        raise ValueError(f'Invalid root quaternion: {path}')
    if source.shape != t.shape or not np.issubdtype(source.dtype, np.integer):
        raise ValueError(f'Invalid source indices: {path}')
    if source[0] < 0 or source[-1] >= len(stamps) or np.any(np.diff(source) != 1):
        raise ValueError(f'Expected contiguous source interval: {path}')
    if not np.array_equal(stamps[source], clip_stamps) or not np.allclose(t-t[0], (stamps[source]-stamps[source[0]])*1e-9, rtol=0, atol=1e-7):
        raise ValueError(f'Skeleton and clip timestamps differ: {path}')
    return q, t-t[0], source


def frame_indices(t, fps):
    grid = np.arange(int(np.floor(t[-1]*fps))+1)/fps
    return np.clip(np.searchsorted(t, grid, side='right')-1, 0, len(t)-1)


def verify_source(root, skeleton, model):
    report = json.loads((root/'diagnostics.json').read_text())
    if hashlib.sha256(skeleton.read_bytes()).hexdigest() != report['input_sha256']:
        raise ValueError('Skeleton differs from the exact input used for retargeting')
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if any(c['model_sha256'] != digest for c in report['clips']):
        raise ValueError('Robot XML differs from retargeting model')


class SkeletonPanel:
    def __init__(self, positions, width, height):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.fig = Figure(figsize=(width/100, height/100), dpi=100, facecolor='white')
        self.canvas = FigureCanvasAgg(self.fig)
        ax = self.fig.add_axes([.02, .03, .96, .86], projection='3d')
        finite = positions[:, 11:].reshape(-1, 3)
        finite = finite[np.isfinite(finite).all(axis=1)]
        if not len(finite):
            raise ValueError('No finite landmarks')
        center = (finite.min(axis=0)+finite.max(axis=0))/2
        radius = max(.3, np.ptp(finite, axis=0).max()*.55)
        ax.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius), zlim=(center[2]-radius, center[2]+radius))
        ax.set_box_aspect((1, 1, 1))
        ax.set_proj_type('ortho')
        ax.view_init(elev=12, azim=-45)
        ax.set_axis_off()
        self.lines = [ax.plot([], [], [], lw=3, color=('#3479ad' if a in (11,13,15,23,25,27,29,31) else '#df8846'))[0] for a,b in CONNECTIONS]
        self.dots = ax.plot([], [], [], 'o', color='#263746', markersize=4)[0]
        self.fig.text(.5, .95, 'Reconstructed human skeleton', ha='center', va='center', fontsize=13, weight='bold')
        self.caption = self.fig.text(.5, .89, '', ha='center', fontsize=9)
        self.width, self.height = width, height

    def render(self, pos, label):
        for (a,b), line in zip(CONNECTIONS, self.lines):
            line.set_data_3d(*pos[[a,b]].T)
        self.dots.set_data_3d(*pos[11:].T)
        self.caption.set_text(label)
        self.canvas.draw()
        rgb = np.asarray(self.canvas.buffer_rgba())[:, :, :3].copy()
        if rgb.shape != (self.height, self.width, 3):
            raise ValueError('Unexpected skeleton canvas dimensions')
        return rgb


def robot_panel(rgb, label):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    width = img.width
    draw.rectangle((0,0,width,51), fill='white')
    try:
        title = ImageFont.truetype('DejaVuSans-Bold.ttf', 17)
        small = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        title = small = ImageFont.load_default()
    draw.text((width/2, 16), 'Unitree G1 | GMR retargeting', font=title, fill='#172534', anchor='mm')
    draw.text((width/2, 37), label, font=small, fill='#172534', anchor='mm')
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skeleton', type=Path, required=True)
    p.add_argument('--motion', type=Path, required=True, help='Directory containing clip_*/retargeted.npz')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--width', type=int, default=1280, help='Total width of both panels')
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--gap-s', type=float, default=.5)
    args = p.parse_args()
    if args.width < 320 or args.width % 4 or args.height < 240 or args.height % 2 or args.fps <= 0:
        p.error('Width must be >=320 and divisible by 4; height >=240 and even; FPS positive')
    if not np.isfinite(args.gap_s) or args.gap_s < 0:
        p.error('Gap duration must be finite and nonnegative')
    if args.output.exists() or args.output.suffix.lower() != '.mp4':
        p.error('Output must be a new .mp4 file')
    if not shutil.which('ffmpeg'):
        p.error('ffmpeg is required (sudo apt install ffmpeg)')
    skeleton = args.skeleton/'skeleton.npz' if args.skeleton.is_dir() else args.skeleton
    verify_source(args.motion, skeleton, args.model)
    with np.load(skeleton, allow_pickle=False) as d:
        positions, stamps = d['corrected_landmarks_m'], d['timestamp_ns']
    if stamps.ndim != 1 or positions.shape != (len(stamps),33,3) or np.any(np.diff(stamps)<=0):
        raise ValueError('Invalid skeleton recording')
    paths = sorted(args.motion.glob('clip_*/retargeted.npz'))
    if not paths:
        p.error('No clip_*/retargeted.npz files found')
    import mujoco as mj
    model = mj.MjModel.from_xml_path(str(args.model))
    if (model.nq, model.njnt) != (36,30):
        raise ValueError('Expected G1 with 29 joints and floating base')
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(1,model.njnt)]
    clips = [(path, *load_clip(path,names,stamps)) for path in paths]
    for prev, curr in zip(clips, clips[1:]):
        if curr[3][0] <= prev[3][-1]:
            raise ValueError('Clips overlap or are out of source order')
    panel_width = args.width//2
    panel = SkeletonPanel(positions[np.concatenate([c[3] for c in clips])], panel_width,args.height)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth,panel_width)
    model.vis.global_.offheight = max(model.vis.global_.offheight,args.height)
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0,0,.65]
    cam.distance, cam.azimuth, cam.elevation = 2.4,135,-12
    args.output.parent.mkdir(parents=True,exist_ok=True)
    black = bytes(args.width*args.height*3)
    nframes = 0
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp)/'comparison.mp4'
        cmd = ['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{args.height}','-r',str(args.fps),'-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
        with mj.Renderer(model,height=args.height,width=panel_width) as renderer:
            proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
            try:
                for ci,(path,q,t,source) in enumerate(clips):
                    if ci:
                        for _ in range(round(args.gap_s*args.fps)):
                            proc.stdin.write(black)
                            nframes += 1
                    indices = frame_indices(t,args.fps)
                    print(f'{path.parent.name}: {source[0]}..{source[-1]} -> {len(indices)} video frames',flush=True)
                    last, packed = None,None
                    for i in indices:
                        if i != last:
                            label = f'{path.parent.name} | source frame {source[i]} | {((stamps[source[i]]-stamps[0])*1e-9):.2f} s'
                            left = panel.render(positions[source[i]],label)
                            data.qpos[:] = q[i]
                            data.qvel[:] = 0
                            mj.mj_forward(model,data)
                            renderer.update_scene(data,camera=cam)
                            right = robot_panel(renderer.render(),label)
                            packed = np.concatenate((left,right),axis=1).tobytes()
                            last = i
                        proc.stdin.write(packed)
                        nframes += 1
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError('FFmpeg encoding failed')
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                raise
        if args.output.exists():
            raise FileExistsError(args.output)
        target.rename(args.output)
    print(f'Saved {args.output}: {nframes} frames, {nframes/args.fps:.2f} s')


if __name__ == '__main__':
    main()

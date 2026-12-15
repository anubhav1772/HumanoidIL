"""Render separate GMR intervals into one presentation MP4, without bridging gaps."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def load_clip(path, names):
    with np.load(path, allow_pickle=False) as d:
        q, t, actual = d['qpos'], d['time_s'], list(d['joint_names'])
    if t.ndim != 1 or len(t) < 2 or q.shape != (len(t), 36) or actual != names:
        raise ValueError(f'Incompatible clip: {path}')
    if not np.isfinite(q).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f'Invalid trajectory: {path}')
    if not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-4):
        raise ValueError(f'Invalid root quaternions: {path}')
    return q, t - t[0]


def frame_indices(t, fps):
    # Zero-order hold at original timestamps; never interpolate across clips.
    grid = np.arange(int(np.floor(t[-1] * fps)) + 1) / fps
    return np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True, help='Directory containing clip_*/retargeted.npz')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--gap-s', type=float, default=0.5, help='Black separator duration between independent clips')
    args = p.parse_args()
    if args.fps <= 0 or min(args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        p.error('Positive FPS and positive even image dimensions required')
    if not np.isfinite(args.gap_s) or args.gap_s < 0:
        p.error('Gap duration must be finite and nonnegative')
    if args.output.suffix.lower() != '.mp4' or args.output.exists():
        p.error('Output must be a new .mp4 file')
    if not shutil.which('ffmpeg'):
        p.error('ffmpeg is required (sudo apt install ffmpeg)')
    paths = sorted(args.motion.glob('clip_*/retargeted.npz'))
    if not paths:
        p.error('No clip_*/retargeted.npz files found')
    import mujoco as mj
    model = mj.MjModel.from_xml_path(str(args.model))
    if (model.nq, model.njnt) != (36, 30):
        raise ValueError('Expected a 29-joint G1 with free base')
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]
    clips = [(path, *load_clip(path, names)) for path in paths]
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0, .65]
    cam.distance, cam.azimuth, cam.elevation = 2.4, 135, -12
    args.output.parent.mkdir(parents=True, exist_ok=True)
    black = bytes(args.width * args.height * 3)
    nframes = 0
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp) / 'render.mp4'
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{args.width}x{args.height}', '-r', str(args.fps), '-i', '-', '-an', '-c:v', 'libx264', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
        with mj.Renderer(model, height=args.height, width=args.width) as renderer:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            try:
                for ci, (path, q, t) in enumerate(clips):
                    if ci:
                        for _ in range(round(args.gap_s * args.fps)):
                            proc.stdin.write(black)
                            nframes += 1
                    indices = frame_indices(t, args.fps)
                    print(f'{path.parent.name}: {len(q)} source frames -> {len(indices)} video frames', flush=True)
                    for i in indices:
                        data.qpos[:] = q[i]
                        data.qvel[:] = 0
                        mj.mj_forward(model, data)
                        renderer.update_scene(data, camera=cam)
                        proc.stdin.write(renderer.render().tobytes())
                        nframes += 1
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError('ffmpeg encoding failed')
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                raise
        if args.output.exists():
            raise FileExistsError(args.output)
        target.rename(args.output)
    print(f'Saved {args.output}: {nframes} frames, {nframes / args.fps:.2f} s')


if __name__ == '__main__':
    main()

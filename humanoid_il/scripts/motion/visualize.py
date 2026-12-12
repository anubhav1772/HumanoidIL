"""Headless side-by-side skeleton animation from a retargeted motion bundle."""
import argparse
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--max-seconds', type=float, default=10.)
    args = p.parse_args()
    if args.fps <= 0 or not np.isfinite(args.max_seconds) or args.max_seconds <= 0 or args.output.exists() or args.output.suffix != '.gif':
        p.error('Expected positive timing and fresh .gif output')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    with np.load(args.motion/'skeletons.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    clips = []
    for kind in ('human', 'robot'):
        pos, parents, fps = data[f'{kind}_pos_w'], data[f'{kind}_parents'], float(data[f'{kind}_fps'])
        if pos.ndim != 3 or pos.shape[-1] != 3 or not np.isfinite(pos).all() or len(pos) < 2 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'Invalid {kind} skeleton')
        if parents.shape != (pos.shape[1],) or any(v < -1 or v >= i for i, v in enumerate(parents)):
            raise ValueError(f'Invalid {kind} hierarchy')
        clips.append((pos, parents, fps))
    duration = min(args.max_seconds, *((len(x)-1)/f for x, _, f in clips))
    times = np.arange(int(np.floor(duration*args.fps))+1)/args.fps
    fig = plt.figure(figsize=(9, 5))
    axes = [fig.add_subplot(121, projection='3d'), fig.add_subplot(122, projection='3d')]
    # Follow each pelvis in XY, preserve absolute height; common metric scale.
    radius = max(0.8, *(float(np.abs(x[:, :, :2]-x[:, :1, :2]).max()) for x, _, _ in clips)) * 1.1
    zmin = min(0., *(float(x[:, :, 2].min()) for x, _, _ in clips))
    zmax = max(float(x[:, :, 2].max()) for x, _, _ in clips)+0.1
    artists = []
    for ax, title, (_, parents, _) in zip(axes, ('Human mocap', 'G1 retargeted'), clips):
        ax.set(title=title, xlim=(-radius, radius), ylim=(-radius, radius), zlim=(zmin, zmax), xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
        ax.set_box_aspect((2*radius, 2*radius, zmax-zmin))
        ax.view_init(elev=15, azim=-65)
        artists.append([(i, parent, ax.plot([], [], [], 'o-', linewidth=2, markersize=3)[0]) for i, parent in enumerate(parents) if parent >= 0])
    def update(index):
        t = times[index]
        fig.suptitle(f'Kinematic comparison | t = {t:.2f} s | pelvis-following XY')
        for (pos, _, fps), lines in zip(clips, artists):
            frame = pos[min(int(round(t*fps)), len(pos)-1)].copy()
            frame[:, :2] -= frame[0, :2]
            for i, parent, line in lines:
                line.set_data_3d(*frame[[parent, i]].T)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(times), interval=1000/args.fps)
    animation.save(args.output, writer=PillowWriter(fps=args.fps))
    plt.close(fig)


if __name__ == '__main__':
    main()

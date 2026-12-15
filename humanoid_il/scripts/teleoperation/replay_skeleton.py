"""Compare raw and reconstructed hip-relative skeletons interactively."""
import argparse
from pathlib import Path

import numpy as np

from humanoid_il.teleoperation.pose import CONNECTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True, help='Reconstruction directory or skeleton.npz')
    p.add_argument('--speed', type=float, default=1.)
    p.add_argument('--show-axes', action='store_true', help='Show proxy segment frames on corrected skeleton')
    args = p.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        p.error('--speed must be positive')
    path = args.motion / 'skeleton.npz' if args.motion.is_dir() else args.motion
    with np.load(path, allow_pickle=False) as data:
        raw, corrected, times = data['raw_landmarks_m'], data['corrected_landmarks_m'], data['time_s']
        origins, quats = data['segment_pos_m'], data['segment_quat_wxyz']
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig = plt.figure(figsize=(11, 6))
    axes = [fig.add_subplot(121, projection='3d'), fig.add_subplot(122, projection='3d')]
    vals = np.concatenate([raw[:, 11:].reshape(-1, 3), corrected[:, 11:].reshape(-1, 3)])
    finite = vals[np.isfinite(vals).all(axis=1)]
    if not len(finite):
        raise ValueError('No valid body landmarks to replay')
    center = (finite.min(axis=0) + finite.max(axis=0)) / 2
    radius = max(.25, float(np.ptp(finite, axis=0).max()) * .55)
    lines, dots = [], []
    for ax, title in zip(axes, ['Raw MediaPipe (calibrated frame)', 'Fixed-length reconstruction']):
        ax.set_title(title)
        ax.set(xlabel='X forward (m)', ylabel='Y left (m)', zlabel='Z up (m)',
               xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
               zlim=(center[2]-radius, center[2]+radius))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=12, azim=0)
        lines.append([ax.plot([], [], [], lw=2)[0] for _ in CONNECTIONS])
        dots.append(ax.plot([], [], [], 'o', markersize=3, color='black')[0])
    frame_lines = []
    if args.show_axes:
        from scipy.spatial.transform import Rotation
        frame_lines = [[axes[1].plot([], [], [], color=color, lw=1)[0] for color in ('r', 'g', 'b')] for _ in range(origins.shape[1])]

    def update(i):
        for pos, links, dot in zip((raw[i], corrected[i]), lines, dots):
            for (a, b), line in zip(CONNECTIONS, links):
                line.set_data_3d(*pos[[a, b]].T)
            dot.set_data_3d(*pos[11:].T)
        for j, triad in enumerate(frame_lines):
            origin, q = origins[i, j], quats[i, j]
            if np.isfinite(q).all():
                r = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                for k, line in enumerate(triad):
                    line.set_data_3d(*np.stack([origin, origin + .07 * r[:, k]]).T)
            else:
                for line in triad:
                    line.set_data_3d([], [], [])
        fig.suptitle(f'Frame {i + 1}/{len(times)} | t={times[i]:.2f}s | hip-relative (not global motion)')
        return [*lines[0], *lines[1], *dots, *(line for triad in frame_lines for line in triad)]
    # Fixed display interval uses recorded median cadence; source timestamps remain unchanged.
    interval = 1000 * np.median(np.diff(times)) / args.speed
    animation = FuncAnimation(fig, update, frames=len(times), interval=max(1., interval), repeat=True)
    plt.show()
    return animation


if __name__ == '__main__':
    main()

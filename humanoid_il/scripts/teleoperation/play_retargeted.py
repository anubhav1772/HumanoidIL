"""Kinematic playback of one MediaPipe-to-GMR clip at its recorded timestamps."""
import argparse
import time
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--speed', type=float, default=1.)
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        p.error('Speed must be positive')
    import mujoco as mj
    import mujoco.viewer
    path = args.motion/'retargeted.npz' if args.motion.is_dir() else args.motion
    with np.load(path,allow_pickle=False) as d:
        q, t, names = d['qpos'], d['time_s'], d['joint_names']
    model = mj.MjModel.from_xml_path(str(args.model)); data = mj.MjData(model)
    actual = [mj.mj_id2name(model,mj.mjtObj.mjOBJ_JOINT,i) for i in range(1,model.njnt)]
    if model.nq != 36 or list(names) != actual or q.shape != (len(t),36) or len(t)<2 or not np.isfinite(q).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Incompatible clip/model')
    with mujoco.viewer.launch_passive(model,data) as viewer:
        viewer.cam.lookat[:] = [0,0,.65]; viewer.cam.distance = 2.4
        viewer.cam.azimuth = 135; viewer.cam.elevation = -12
        while viewer.is_running():
            start = time.monotonic()
            for i in range(len(q)):
                if not viewer.is_running(): return
                delay = start + (t[i]-t[0])/args.speed - time.monotonic()
                if delay > 0: time.sleep(delay)
                with viewer.lock():
                    data.qpos[:] = q[i]; data.qvel[:] = 0; mj.mj_forward(model,data)
                viewer.sync()
            if args.once: break


if __name__ == '__main__':
    main()

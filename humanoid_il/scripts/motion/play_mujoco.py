"""Play a HumanoidIL reference on a G1 MJCF, without integrating dynamics."""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from humanoid_il.motion.reference import load_reference, reorder, sha256


def joint_layout(model, mj):
    if (model.nq, model.nv, model.njnt) != (36, 35, 30):
        raise ValueError('Expected a floating-base 29-DoF G1 model')
    free = [i for i in range(model.njnt) if model.jnt_type[i] == mj.mjtJoint.mjJNT_FREE]
    hinges = [i for i in range(model.njnt) if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE]
    if len(free) != 1 or len(hinges) != 29:
        raise ValueError('Expected exactly one free joint and 29 hinge joints')
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in hinges]
    return int(model.jnt_qposadr[free[0]]), np.asarray(model.jnt_qposadr[hinges]), names


def configuration_sequence(ref, model, mj):
    root, adr, names = joint_layout(model, mj)
    qpos = np.broadcast_to(model.qpos0, (len(ref['joint_pos']), model.nq)).copy()
    qpos[:, root:root+3] = ref['root_pos_w']
    qpos[:, root+3:root+7] = ref['root_quat_wxyz']
    qpos[:, adr] = reorder(ref['joint_pos'], ref['joint_names'], names)
    return qpos, root



def video_indices(nframes, source_fps, output_fps, speed=1.0):
    if nframes < 1 or any(not math.isfinite(v) or v <= 0 for v in (source_fps, output_fps, speed)):
        raise ValueError('Invalid frame count or playback rate')
    # Sample nearest reference frame at each output timestamp, independent of wall-clock rendering speed.
    count = max(1, math.ceil(nframes * output_fps / (source_fps * speed) - 1e-10))
    indices = np.floor(np.arange(count) * source_fps * speed / output_fps + 0.5).astype(int)
    return np.clip(indices, 0, nframes-1)


def record_video(args, mj, model, data, qpos, root, fps):
    import imageio.v2 as imageio

    indices = video_indices(len(qpos), fps, args.video_fps, args.speed)
    args.record_video.parent.mkdir(parents=True, exist_ok=True)
    # Keep all changes in the in-memory model; do not alter the source MJCF or reference.
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor')
    if floor_id >= 0:
        mat_id = int(model.geom_matid[floor_id])
        if mat_id >= 0:
            model.mat_rgba[mat_id, :3] = (0.30, 0.34, 0.40)
        else:
            model.geom_rgba[floor_id, :3] = (0.30, 0.34, 0.40)
    model.vis.headlight.ambient[:] = (0.30, 0.30, 0.30)
    model.vis.headlight.diffuse[:] = (0.65, 0.65, 0.65)
    model.vis.headlight.specular[:] = (0.20, 0.20, 0.20)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = qpos[0, root:root+3]
    camera.distance = args.camera_distance
    camera.azimuth = 135
    camera.elevation = -15
    # Preserve the original geometry visibility groups, including the floor.
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    tmp = args.record_video.with_name(args.record_video.stem + '.partial.mp4')
    try:
        with mj.Renderer(model, height=args.height, width=args.width) as renderer:
            with imageio.get_writer(str(tmp), fps=args.video_fps, codec='libx264', pixelformat='yuv420p', macro_block_size=1) as writer:
                for k, i in enumerate(indices):
                    data.qpos[:] = qpos[i]
                    data.qvel[:] = 0
                    mj.mj_forward(model, data)
                    if not args.fixed_camera:
                        camera.lookat[:] = qpos[i, root:root+3]
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    writer.append_data(renderer.render())
                    if k % 100 == 0:
                        print(f'Rendering frame {k+1}/{len(indices)}', flush=True)
        tmp.replace(args.record_video)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f'Saved {len(indices)} frames at {args.video_fps:g} FPS to {args.record_video}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True, help='Retargeted clip directory or reference.npz')
    parser.add_argument('--model', type=Path, required=True, help='GMR G1 29-DoF MJCF, including its mesh dependencies')
    parser.add_argument('--speed', type=float, default=1.0, help='Playback speed multiplier')
    parser.add_argument('--once', action='store_true', help='Play once instead of looping')
    parser.add_argument('--fixed-camera', action='store_true', help='Do not follow the root')
    parser.add_argument('--check-only', action='store_true', help='Verify FK without opening a viewer')
    parser.add_argument('--record-video', type=Path, help='Render a single pass to an MP4 instead of opening the interactive viewer')
    parser.add_argument('--video-fps', type=int, default=25)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--camera-distance', type=float, default=2.8)
    args = parser.parse_args()
    if args.check_only and args.record_video:
        parser.error('--check-only and --record-video are mutually exclusive')
    if args.video_fps < 1 or min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        parser.error('Video FPS must be positive and dimensions must be positive even integers')
    if not math.isfinite(args.camera_distance) or args.camera_distance <= 0:
        parser.error('--camera-distance must be finite and positive')
    if args.record_video and (args.record_video.suffix.lower() != '.mp4' or args.record_video.exists()):
        parser.error('--record-video must be a new .mp4 path')
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be finite and positive')
    if not args.model.is_file():
        parser.error('--model must point to an existing MJCF file')
    path = args.motion/'reference.npz' if args.motion.is_dir() else args.motion
    ref = load_reference(path)
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(args.model.resolve()))
    data = mj.MjData(model)
    qpos, root = configuration_sequence(ref, model, mj)
    fps = float(ref['fps'])
    print(f'{len(qpos)} frames | {fps:g} Hz | model SHA256: {sha256(args.model)}', flush=True)
    print(f'Max joint excursion: {np.ptp(ref["joint_pos"], axis=0).max():.6f} rad', flush=True)
    skeleton_path = path.parent/'skeletons.npz'
    if skeleton_path.is_file():
        with np.load(skeleton_path, allow_pickle=False) as s:
            names = s['robot_names'].tolist()
            expected = s['robot_pos_w']
            if expected.shape != (len(qpos), len(names), 3) or not np.isclose(float(s['robot_fps']), fps):
                raise ValueError('Skeleton and reference shapes or rates differ')
        ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) for name in names]
        if -1 in ids:
            missing = [name for name, i in zip(names, ids) if i == -1]
            raise ValueError(f'MJCF does not contain saved FK bodies: {missing}; use original GMR model')
        max_error, squared_error = 0., 0.
        for i, frame in enumerate(qpos):
            data.qpos[:] = frame
            mj.mj_forward(model, data)
            error = np.linalg.norm(data.xpos[ids]-expected[i], axis=-1)
            max_error = max(max_error, float(error.max()))
            squared_error += float(np.sum(error**2))
        print(f'MuJoCo FK RMSE: {math.sqrt(squared_error/(len(qpos)*len(ids))):.6g} m | max: {max_error:.6g} m', flush=True)
        if max_error > 1e-4:
            raise ValueError('FK mismatch > 0.1 mm; verify GMR asset version')
    else:
        print('No skeletons.npz found; cross-check skipped', flush=True)
    if args.check_only:
        return
    if args.record_video:
        record_video(args, mj, model, data, qpos, root, fps)
        return
    import mujoco.viewer

    # All states are assigned directly; no mj_step and no policy inference.
    data.qpos[:] = qpos[0]
    mj.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = qpos[0, root:root+3]
            viewer.cam.distance = args.camera_distance
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15
        start = time.perf_counter()
        last_index = -1
        while viewer.is_running():
            tick = int((time.perf_counter()-start)*fps*args.speed)
            if args.once and tick >= len(qpos):
                break
            index = tick % len(qpos)
            if index != last_index:
                with viewer.lock():
                    data.qpos[:] = qpos[index]
                    data.qvel[:] = 0
                    mj.mj_forward(model, data)
                    if not args.fixed_camera:
                        viewer.cam.lookat[:] = qpos[index, root:root+3]
                last_index = index
            viewer.sync()
            time.sleep(min(0.01, 0.5/(fps*args.speed)))


if __name__ == '__main__':
    main()

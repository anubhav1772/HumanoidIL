"""Kinematic G1 USD playback and named-body FK comparison; no physics steps."""
import argparse
import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace



def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True, help='Retargeted clip directory')
    p.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    p.add_argument('--max-frames', type=int)
    p.add_argument('--record-video', action='store_true')
    p.add_argument('--video-stride', type=int, default=2)
    p.add_argument('--video-usd', action='store_true', help='Diagnostic CPU/USD rendering without Fabric; requires --record-video --device cpu')
    p.add_argument('--video-warmup', type=int, default=5, help='Extra render-only ticks on first pose (not recorded)')
    p.add_argument('--fk-tolerance', type=float, default=0.02, help='Diagnostic max body-origin error in metres')
    p.add_argument('--strict-fk', action='store_true', help='Fail if max matched-body error exceeds tolerance')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.max_frames is not None and args.max_frames < 2:
        p.error('--max-frames must be >=2')
    if args.video_stride < 1 or not math.isfinite(args.fk_tolerance) or args.fk_tolerance <= 0:
        p.error('Invalid video stride or FK tolerance')
    if args.video_warmup < 0:
        p.error('--video-warmup must be nonnegative')
    if args.video_usd and (not args.record_video or args.device != 'cpu'):
        p.error('--video-usd requires --record-video --device cpu')
    if args.record_video and getattr(args, 'visualizer', None) is not None:
        p.error('Omit --visualizer/--viz with --record-video')
    args.output.mkdir(parents=True, exist_ok=False)
    # Same headless Kit setup as existing BC recorder.
    if args.record_video:
        args.enable_cameras = True
        args.headless = True
    print('[play_reference] Launching Isaac Sim before motion imports', flush=True)
    launcher = AppLauncher(args)
    print('[play_reference] Isaac Sim launched', flush=True)
    run = dict(status='running', physics_steps=0, mode='kinematic', motion=str(args.motion))
    recorder = None

    def mark(stage):
        run['stage'] = stage
        print(f'[play_reference] {stage}', flush=True)

    try:
        import torch
        import numpy as np

        from humanoid_il.motion.playback import fk_summary, from_wxyz, match_bodies, quaternion_order, rotation_error, to_wxyz
        from humanoid_il.motion.reference import load_reference, reorder, sha256
        print('[play_reference] Motion dependencies imported', flush=True)
        path = args.motion/'reference.npz'
        ref = load_reference(path)
        fps = float(ref['fps'])
        n = min(len(ref['joint_pos']), args.max_frames or len(ref['joint_pos']))
        if args.record_video and n < args.video_stride:
            p.error('Clip too short for video stride')
        with np.load(args.motion/'skeletons.npz', allow_pickle=False) as s:
            source_names = s['robot_names'].tolist()
            expected = s['robot_pos_w'][:n].copy()
            if expected.shape != (n, len(source_names), 3) or not np.isfinite(expected).all() or not np.isclose(float(s['robot_fps']), fps):
                raise ValueError('Invalid or inconsistent MuJoCo skeleton data')
        run.update(reference_sha256=sha256(path), skeleton_sha256=sha256(args.motion/'skeletons.npz'), frames=n, fps=fps)
        print(f'[play_reference] Loaded {n} frames at {fps:g} Hz', flush=True)
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationContext
        from isaaclab_physx.physics import PhysxCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.utils import configclass
        from humanoid_il.assets.unitree.unitree import G1_CFG

        def cpu(value):
            value = value.torch if hasattr(value, 'torch') else value
            return value.detach().cpu().numpy().copy() if isinstance(value, torch.Tensor) else np.asarray(value).copy()

        #@configclass
        #class PlaybackScene(InteractiveSceneCfg):
        #    ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg())
        #    robot = G1_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
        #    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=1500.0))
        
        @configclass
        class PlaybackScene(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path='/World/ground',
                spawn=sim_utils.GroundPlaneCfg(color=(0.15, 0.18, 0.22))
            )

            robot = G1_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')

            light = AssetBaseCfg(
                prim_path='/World/light',
                spawn=sim_utils.DomeLightCfg(intensity=500.0)
            )

        viz = None
        video_offset = np.zeros(3, dtype=np.float32)
        if args.record_video:
            from isaaclab_visualizers.kit import KitVisualizerCfg
            # Center the full clip in the view without changing the saved reference.
            # Keep world Z unchanged to retain the original ground relationship.
            bounds_min = expected.min(axis=(0, 1))
            bounds_max = expected.max(axis=(0, 1))
            center = (bounds_min + bounds_max) / 2
            video_offset[:2] = -center[:2]
            center = center + video_offset
            span = float(np.linalg.norm(bounds_max-bounds_min))
            #eye = center + np.array([3.0, -4.0, 1.7])*max(0.55, span/2.5)
            eye = center + np.array([2.2, -3.0, 1.3])*max(0.55, span/2.5)
            viz = [KitVisualizerCfg(origin_type='world', eye=tuple(map(float, eye)), lookat=tuple(map(float, center)),
                                    window_width=1280, window_height=720, background_color=(0.15, 0.18, 0.22), headless=True)]
            run.update(video_world_translation_m=video_offset.tolist(), video_camera_eye_m=eye.tolist(),
                       video_camera_target_m=center.tolist(), source_body_bounds_m=[bounds_min.tolist(), bounds_max.tolist()],
                       video_use_fabric=not args.video_usd, video_warmup=args.video_warmup)
            print(f'[play_reference] Video offset={video_offset}, eye={eye}, lookat={center}, Fabric={not args.video_usd}', flush=True)
        print('[play_reference] Creating simulation context', flush=True)
        sim_kwargs = dict(device=args.device, dt=1/fps, render_interval=1, visualizer_cfgs=viz, physics=PhysxCfg())
        if args.video_usd:
            sim_kwargs['use_fabric'] = False
        sim = SimulationContext(sim_utils.SimulationCfg(**sim_kwargs))
        scene = InteractiveScene(PlaybackScene(num_envs=1, env_spacing=5.0))
        print('[play_reference] Resetting scene', flush=True)
        sim.reset()
        print('[play_reference] Scene initialized', flush=True)
        mark('Accessing articulation')
        robot = scene['robot']
        data = robot.data
        mark('Reading joint and body names')
        names = list(data.joint_names)
        bodies = list(data.body_names)
        run.update(isaac_joint_names=names, isaac_body_names=bodies, mujoco_body_names=source_names)
        mark('Matching body names')
        common, src_ids, dst_ids = match_bodies(source_names, bodies)
        mark('Reordering reference joints')
        q = reorder(ref['joint_pos'][:n], ref['joint_names'], names)
        mark('Reading scene origin')
        origin = cpu(scene.env_origins)[0] + video_offset
        # Only pose is applied; no physics integration.
        mark('Checking forward-kinematics API')
        forward = getattr(sim, 'forward', None)
        if not callable(forward):
            manager = getattr(sim, 'backend_manager', None)
            forward = getattr(manager, 'forward', None)
        if not callable(forward):
            raise RuntimeError('Installed Isaac Lab has no recognized kinematics-only forward() API; no physics step substituted')
        mark('Initial forward kinematics')
        forward()
        mark('Reading initial root quaternion')
        initial_quat = cpu(data.root_link_quat_w)[0]
        run['initial_root_quaternion'] = initial_quat.tolist()
        order = quaternion_order(initial_quat)
        print(f'[play_reference] Quaternion order: {order}', flush=True)
        run.update(quaternion_order=order, matched_bodies=common,
                   unmatched_mujoco_bodies=sorted(set(source_names)-set(common)), unmatched_isaac_bodies=sorted(set(bodies)-set(common)))
        if args.record_video:
            from isaaclab.envs.utils.video_recorder import VideoRecorder
            from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
            recorder = VideoRecorder(VideoRecorderCfg(source='visualizer:kit', output_dir=str(args.output/'videos'),
                                      output_filename_prefix='reference', video_length=n, video_interval=0, step_offset=0,
                                      frame_stride=args.video_stride), SimpleNamespace(sim=sim, scene=scene, step_dt=1/fps))
        device = sim.device
        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
        poses = []
        root_errors, rot_errors, joint_errors = [], [], []
        for i in range(n):
            run['frame_index'] = i
            if i == 0:
                mark('First frame: checking app state and constructing pose')
            if not launcher.app.is_running():
                raise RuntimeError('App closed before completing playback')
            target_pos = ref['root_pos_w'][i]+origin
            quat = ref['root_quat_wxyz'][i]
            pose = tensor(np.concatenate((target_pos, from_wxyz(quat, order))))
            if i == 0:
                mark('First frame: writing root and joints')
            if hasattr(robot, 'write_root_link_pose_to_sim_index'):
                robot.write_root_link_pose_to_sim_index(root_pose=pose)
                robot.write_joint_position_to_sim_index(position=tensor(q[i]))
            else:
                robot.write_root_pose_to_sim(pose)
                robot.write_joint_state_to_sim(tensor(q[i]), torch.zeros_like(tensor(q[i])))
            if i == 0:
                mark('First frame: forwarding kinematics')
            forward()
            # Refresh cached link data without integrating the dynamics.
            if i == 0:
                mark('First frame: updating articulation buffers')
            robot.update(1/fps)
            if i == 0:
                mark('First frame: reading pose and joints')
            actual_pos = cpu(data.root_link_pos_w)[0]
            actual_quat = to_wxyz(cpu(data.root_link_quat_w)[0], order)
            root_errors.append(float(np.linalg.norm(actual_pos-target_pos)))
            rot_errors.append(rotation_error(actual_quat, quat))
            joint_errors.append(float(np.max(np.abs(cpu(data.joint_pos)[0]-q[i]))))
            if not np.isfinite(root_errors[-1]+rot_errors[-1]+joint_errors[-1]) or max(root_errors[-1], rot_errors[-1], joint_errors[-1]) > 1e-3:
                raise RuntimeError(f'Pose write/readback mismatch at frame {i}: root={root_errors[-1]}, rotation={rot_errors[-1]}, joints={joint_errors[-1]}')
            if i == 0:
                mark('First frame: reading link positions')
            poses.append(cpu(data.body_link_pos_w)[0, dst_ids]-origin)
            run['frames_processed'] = i + 1
            if args.record_video:
                if i == 0:
                    for _ in range(args.video_warmup):
                        sim.render()
                sim.render()
                recorder.step()
            if i % 50 == 0:
                print(f'frame {i+1}/{n}', flush=True)
        if recorder is not None:
            recorder.close()
            recorder = None
            videos = list((args.output/'videos').glob('*.mp4'))
            if len(videos) != 1 or videos[0].stat().st_size == 0:
                raise RuntimeError('Expected one nonempty recorded video')
        poses = np.asarray(poses)
        summary = fk_summary(poses, expected[:, src_ids], common)
        report = dict(**summary, frames=n, fps=fps, max_root_readback_m=max(root_errors),
                      max_rotation_readback_rad=max(rot_errors), max_joint_readback_rad=max(joint_errors),
                      fk_tolerance_m=args.fk_tolerance, fk_within_tolerance=summary['max_m'] <= args.fk_tolerance,
                      physics_validated=False)
        np.savez_compressed(args.output/'fk_comparison.npz', names=np.asarray(common), isaac_pos_w=poses,
                            mujoco_pos_w=expected[:, src_ids], fps=np.asarray(fps))
        (args.output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(report, indent=2), flush=True)
        if args.strict_fk and not report['fk_within_tolerance']:
            raise RuntimeError('Matched body FK exceeds diagnostic tolerance')
        run['status'] = 'complete'
        mark('Playback complete')
    except BaseException as exc:
        run.update(status='failed', exception_type=type(exc).__name__, exception_message=str(exc), traceback=traceback.format_exc())
        # Kit shutdown can terminate the interpreter before Python prints an uncaught error.
        # Persist and print the original exception BEFORE closing Kit.
        (args.output/'run.json').write_text(json.dumps(run, indent=2)+'\n')
        print(f'[play_reference] FAILED at {run.get("stage", "startup")}: {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()
        raise
    finally:
        (args.output/'run.json').write_text(json.dumps(run, indent=2)+'\n')
        try:
            if recorder is not None:
                recorder.close()
        finally:
            launcher.app.close()


if __name__ == '__main__':
    main()

"""Retarget complete recorded MediaPipe intervals with pinned GMR, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from humanoid_il.teleoperation.gmr_adapter import BODY_NAMES, TargetAdapter, ik_config, valid_intervals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--min-frames', type=int, default=15)
    p.add_argument('--measured-only', action='store_true')
    p.add_argument('--all-clips', action='store_true')
    p.add_argument('--list-only', action='store_true')
    p.add_argument('--root-height', choices=['ankle', 'fixed'], default='ankle')
    args = p.parse_args()
    path = args.motion/'skeleton.npz' if args.motion.is_dir() else args.motion
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    clips, good = valid_intervals(arrays, args.min_frames, args.measured_only)
    stamps = arrays['timestamp_ns']
    print(f'Complete eligible frames: {good.sum()}/{len(good)}; intervals >= {args.min_frames} frames: {len(clips)}')
    for a, b in clips:
        print(f'[{a}, {b}) | {b-a} frames | {(stamps[b-1]-stamps[a])*1e-9:.2f} s')
    if args.list_only:
        return
    if not clips:
        p.error('No eligible intervals; try a smaller --min-frames or recovered skeleton')
    if args.output.exists():
        p.error('--output must be fresh')
    import mujoco as mj
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import IK_CONFIG_DICT
    cal = json.loads(args.calibration.read_text())
    clips = clips if args.all_clips else [max(clips, key=lambda c: c[1]-c[0])]
    config = ik_config()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'ik_config.json').write_text(json.dumps(config, indent=2)+'\n')
    key = 'humanoidil_mediapipe'
    old = IK_CONFIG_DICT.get(key)
    reports = []
    # Register a custom config in this process only; never change GMR installation.
    try:
        IK_CONFIG_DICT[key] = {'unitree_g1': args.output/'ik_config.json'}
        for ci, (a,b) in enumerate(clips):
            solver = GeneralMotionRetargeting(src_human=key, tgt_robot='unitree_g1', verbose=False, use_velocity_limit=False)
            model = solver.model
            if (model.nq, model.nv, model.njnt) != (36,35,30) or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
                raise ValueError('Expected G1 free base and 29 joints')
            if any(model.jnt_type[i] != mj.mjtJoint.mjJNT_HINGE for i in range(1,model.njnt)):
                raise ValueError('Expected hinge joints')
            data = mj.MjData(model); mj.mj_forward(model,data)
            ids = {name: mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name) for name in BODY_NAMES}
            if min(ids.values()) < 0:
                raise ValueError('GMR model missing expected body')
            adapter = TargetAdapter(cal, {k:data.xpos[i].copy() for k,i in ids.items()}, {k:data.xmat[i].reshape(3,3).copy() for k,i in ids.items()}, args.root_height)
            rows, residuals, errors = [], [], []
            target_names = list(config['ik_match_table1'])
            for i in range(a,b):
                target = adapter.frame(arrays['corrected_landmarks_m'][i], arrays['segment_quat_wxyz'][i])
                q = np.asarray(solver.retarget(target), float).copy()
                if q.shape != (36,) or not np.isfinite(q).all():
                    raise ValueError(f'Invalid IK result at source frame {i}')
                q[3:7] /= np.linalg.norm(q[3:7])
                if rows and q[3:7] @ rows[-1][3:7] < 0:
                    q[3:7] *= -1
                rows.append(q); residuals.append(float(solver.error1()))
                data.qpos[:] = q; mj.mj_forward(model,data)
                errors.append([np.linalg.norm(data.xpos[ids[name]]-target[name][0]) for name in target_names if config['ik_match_table1'][name][1] > 0])
            q = np.stack(rows); t = (stamps[a:b]-stamps[a])*1e-9
            jnames = [mj.mj_id2name(model,mj.mjtObj.mjOBJ_JOINT,i) for i in range(1,30)]
            adr = model.jnt_qposadr[1:]; joints = q[:,adr]
            speed = np.abs(np.diff(joints,axis=0)/np.diff(t)[:,None]); limited = model.jnt_limited[1:].astype(bool); ranges=model.jnt_range[1:]
            violation = ((joints < ranges[:,0]-1e-5)|(joints > ranges[:,1]+1e-5)) & limited
            out = args.output/f'clip_{ci:03d}'; out.mkdir()
            status = arrays.get('segment_status', arrays['segment_valid'].astype(np.int8))[a:b]
            np.savez_compressed(out/'retargeted.npz', qpos=q, time_s=t, source_frame=np.arange(a,b), timestamp_ns=stamps[a:b], joint_names=jnames, segment_status=status, segment_names=arrays['segment_names'])
            report = dict(clip=out.name, interval=[a,b], frames=b-a, duration_s=float(t[-1]), weighted_ik_error_mean=float(np.mean(residuals)), position_error_mean_m={name:float(v) for name,v in zip([name for name in target_names if config['ik_match_table1'][name][1]>0], np.mean(errors,axis=0))}, joint_speed_p95_rad_s=float(np.percentile(speed,95)), joint_speed_max_rad_s=float(speed.max()), joint_limit_violation_frames=int(violation.any(axis=1).sum()), model_sha256=hashlib.sha256(Path(solver.xml_file).read_bytes()).hexdigest())
            reports.append(report); print(json.dumps(report,indent=2,allow_nan=False))
    finally:
        if old is None: IK_CONFIG_DICT.pop(key,None)
        else: IK_CONFIG_DICT[key]=old
    report = dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest(), root_height_mode=args.root_height, measured_only=args.measured_only, eligible_fraction=float(good.mean()), clips=reports, global_root_translation_available=False, physics_validated=False, reference_rate='original timestamps; no interpolation across gaps')
    (args.output/'diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()

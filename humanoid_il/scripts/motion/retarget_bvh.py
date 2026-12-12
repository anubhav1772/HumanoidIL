"""Retarget one LAFAN1 BVH clip with external GMR; export named reference arrays."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from humanoid_il.motion.bvh import metadata
from humanoid_il.motion.reference import audit, make_reference, reorder, sha256, validate_reference


def retarget(args):
    import mujoco as mj
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file
    from general_motion_retargeting.params import IK_CONFIG_DICT

    if args.output.exists():
        raise ValueError('Output must be a fresh directory')
    meta = metadata(args.bvh)
    frames, height = load_bvh_file(str(args.bvh), format='lafan1')
    if len(frames) != meta['frames']:
        raise ValueError(f'BVH frame count mismatch: header={meta["frames"]}, loader={len(frames)}')
    if args.max_frames is not None:
        if args.max_frames < 2:
            raise ValueError('max_frames must be >=2')
        frames = frames[:args.max_frames]
    if args.human_height is not None:
        if not np.isfinite(args.human_height) or args.human_height <= 0:
            raise ValueError('human_height must be positive and finite')
        height = args.human_height
    info = json.loads(args.deployment_info.read_text())
    names = info['observation_joint_names']
    if info['task'] != 'g1_loco' or len(names) != 29 or len(set(names)) != 29:
        raise ValueError('Expected G1 deployment metadata')
    # The target cadence is tied to the existing G1 environment by default.
    target_fps = args.fps if args.fps is not None else 1/float(info['policy_dt'])
    solver = GeneralMotionRetargeting(src_human='bvh_lafan1', tgt_robot='unitree_g1', actual_human_height=height,
                                     verbose=False, use_velocity_limit=False)
    model = solver.model
    if (model.nq, model.nv, model.njnt) != (36, 35, 30) or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError('Expected floating-base 29-DoF G1')
    ids = list(range(1, model.njnt))
    if any(model.jnt_type[i] != mj.mjtJoint.mjJNT_HINGE for i in ids):
        raise ValueError('Expected 29 hinge joints')
    src_names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in ids]
    if set(src_names) != set(names):
        raise ValueError('GMR and HumanoidIL G1 joint names differ')
    adr = model.jnt_qposadr[ids]
    # Preserve original world-space skeleton before GMR modifies its targets.
    human = np.stack([[np.asarray(frame[name][0], dtype=np.float32) for name in meta['names']] for frame in frames])
    if not np.isfinite(human).all():
        raise ValueError('Nonfinite human skeleton')
    qpos, errors = [], []
    for i, frame in enumerate(frames):
        q = np.asarray(solver.retarget(frame), dtype=np.float64).copy()
        if q.shape != (36,) or not np.isfinite(q).all():
            raise ValueError(f'Invalid GMR result at frame {i}')
        qpos.append(q)
        errors.append([solver.error1() if solver.use_ik_match_table1 else 0., solver.error2() if solver.use_ik_match_table2 else 0.])
        if i % 100 == 0:
            print(f'frame {i+1}/{len(frames)}', flush=True)
    qpos, errors = np.asarray(qpos), np.asarray(errors)
    if not np.isfinite(errors).all():
        raise ValueError('Nonfinite IK residual')
    joints = reorder(qpos[:, adr], src_names, names)
    ref = make_reference(qpos[:, :3], qpos[:, 3:7], joints, names, meta['fps'], target_fps)
    validate_reference(ref, names)
    order = [src_names.index(name) for name in names]
    limits = model.jnt_range[ids][order] if np.all(model.jnt_limited[ids]) else None
    report = audit(ref, info['velocity_limits'], limits)
    report.update(gmr_weighted_residual_mean=errors.mean(axis=0).tolist(), gmr_weighted_residual_max=errors.max(axis=0).tolist())
    # Kinematic FK for skeleton visualizations, in the same resampled time base.
    data = mj.MjData(model)
    body_names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    parents = np.asarray(model.body_parentid[1:])-1
    robot = []
    j_src = reorder(ref['joint_pos'], names, src_names)
    for i in range(len(j_src)):
        data.qpos[:3] = ref['root_pos_w'][i]
        data.qpos[3:7] = ref['root_quat_wxyz'][i]
        data.qpos[adr] = j_src[i]
        mj.mj_forward(model, data)
        robot.append(data.xpos[1:].copy())
    robot = np.asarray(robot, dtype=np.float32)
    if not np.isfinite(robot).all():
        raise ValueError('Nonfinite robot FK')
    provenance = dict(source=str(args.bvh), source_sha256=sha256(args.bvh), source_fps=meta['fps'],
                      source_frames=meta['frames'], processed_frames=len(frames), human_height_m=float(height),
                      target_fps=float(target_fps), gmr_model_sha256=sha256(solver.xml_file),
                      gmr_config_sha256=sha256(IK_CONFIG_DICT['bvh_lafan1']['unitree_g1']),
                      deployment_info_sha256=sha256(args.deployment_info), backend='GMR',
                      gmr_revision=args.gmr_revision, joint_order='HumanoidIL observation_joint_names',
                      quaternion='wxyz body-to-world', coordinate_frame='Z-up world, GMR convention',
                      physics_validated=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp)/'motion'
        out.mkdir()
        np.savez_compressed(out/'reference.npz', **ref)
        np.savez_compressed(out/'skeletons.npz', human_pos_w=human, human_names=np.asarray(meta['names']),
                            human_parents=np.asarray(meta['parents']), human_fps=np.asarray(meta['fps']),
                            robot_pos_w=robot, robot_names=np.asarray(body_names), robot_parents=parents,
                            robot_fps=ref['fps'])
        for name, value in [('metadata.json', provenance), ('audit.json', report)]:
            (out/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
        if args.output.exists():
            raise ValueError('Output appeared during processing')
        out.rename(args.output)
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bvh', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deployment-info', type=Path, default=Path('deployment_info.json'))
    p.add_argument('--max-frames', type=int)
    p.add_argument('--fps', type=float)
    p.add_argument('--human-height', type=float)
    p.add_argument('--gmr-revision', help='Record the externally installed GMR git revision')
    retarget(p.parse_args())


if __name__ == '__main__':
    main()

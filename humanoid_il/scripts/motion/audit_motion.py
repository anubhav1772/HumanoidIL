"""Audit one GMR G1 reference with collision geometry; no rendering or dynamics."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from humanoid_il.motion.quality import foot_metrics, penetration_pairs, summarize_feet
from humanoid_il.motion.reference import load_reference, sha256
from humanoid_il.scripts.motion.play_mujoco import configuration_sequence

FOOT_NAMES = ('left_ankle_roll_link', 'right_ankle_roll_link')


def probe_layout(model, mj):
    floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor')
    if floor < 0 or model.geom_type[floor] != mj.mjtGeom.mjGEOM_PLANE or model.geom_bodyid[floor] != 0:
        raise ValueError('Expected a world-attached plane named floor')
    if model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_CONTACT):
        raise ValueError('Model contact detection is disabled')
    ids = []
    for name in FOOT_NAMES:
        body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise ValueError(f'Missing foot body {name}')
        # Select collision spheres, never the visual foot mesh.
        active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        geoms = np.flatnonzero((model.geom_bodyid == body) & active)
        if len(geoms) != 4 or np.any(model.geom_type[geoms] != mj.mjtGeom.mjGEOM_SPHERE):
            raise ValueError(f'{name}: expected four collision spheres in original GMR G1; got {geoms.tolist()}')
        if not np.all((model.geom_contype[geoms] & model.geom_conaffinity[floor]) | (model.geom_conaffinity[geoms] & model.geom_contype[floor])):
            raise ValueError(f'{name}: collision masks do not allow sphere-floor contact')
        ids.append(geoms)
    return floor, np.asarray(ids)


def joint_diagnostics(ref, model, mj, qpos, tolerance, deployment_info):
    names, ids = [], []
    for j in range(model.njnt):
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
            ids.append(j)
            names.append(mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j))
    adr = model.jnt_qposadr[ids]
    q = qpos[:, adr]
    bounds = model.jnt_range[ids]
    limited = model.jnt_limited[ids].astype(bool)
    excess = np.maximum(0., np.maximum(bounds[:, 0]-q, q-bounds[:, 1]))
    excess[:, ~limited] = 0.
    invalid = excess > tolerance
    seg_speed = np.abs(np.diff(q, axis=0))*float(ref['fps'])
    joint_rows = dict(zip(names, [dict(limited=bool(limited[k]), max_limit_excess_rad=float(excess[:, k].max()),
                                    violation_frames=int(invalid[:, k].sum()), max_segment_speed_rad_s=float(seg_speed[:, k].max())) for k in range(len(ids))]))
    report = dict(limited_joints=int(limited.sum()), violation_frames=int(invalid.any(axis=1).sum()),
                  max_limit_excess_rad=float(excess.max()), max_segment_speed_rad_s=float(seg_speed.max()), joints=joint_rows)
    if deployment_info:
        info = json.loads(deployment_info.read_text())
        source_names, limits = info['observation_joint_names'], np.asarray(info['velocity_limits'], dtype=float)
        if len(source_names) != 29 or set(source_names) != set(names) or limits.shape != (29,) or not np.isfinite(limits).all() or (limits <= 0).any():
            raise ValueError('Invalid deployment velocity-limit metadata')
        limits = limits[[source_names.index(name) for name in names]]
        bad = seg_speed > limits
        report['velocity_violation_segments'] = int(bad.any(axis=1).sum())
        report['velocity_limits_source'] = str(deployment_info)
        for k, name in enumerate(names):
            joint_rows[name].update(velocity_limit_rad_s=float(limits[k]), velocity_violation_segments=int(bad[:, k].sum()))
    return report, invalid.any(axis=1)


def update_pairs(summary, pairs, i):
    for pair, depth in pairs.items():
        row = summary.setdefault(pair, dict(frames=0, max_depth_m=0., worst_frame=i))
        row['frames'] += 1
        if depth > row['max_depth_m']:
            row.update(max_depth_m=depth, worst_frame=i)


def run(args):
    import mujoco as mj

    path = args.motion/'reference.npz' if args.motion.is_dir() else args.motion
    ref = load_reference(path)
    fps = float(ref['fps'])
    model_hash = sha256(args.model)
    meta = path.parent/'metadata.json'
    if meta.is_file():
        expected = json.loads(meta.read_text()).get('gmr_model_sha256')
        if expected and expected != model_hash:
            raise ValueError('MJCF hash differs from retargeting provenance; use the original model')
    model = mj.MjModel.from_xml_path(str(args.model.resolve()))
    data = mj.MjData(model)
    qpos, _ = configuration_sequence(ref, model, mj)
    floor, probes = probe_layout(model, mj)
    data.qpos[:] = qpos[0]
    mj.mj_fwdPosition(model, data)
    if not np.allclose(data.geom_xmat[floor].reshape(3, 3)[:, 2], [0, 0, 1], atol=1e-6):
        raise ValueError('Only horizontal Z-up ground is supported')
    ground_z = float(data.geom_xpos[floor, 2])
    radii = model.geom_size[probes, 0]
    n = len(qpos)
    centers = np.empty((n, 2, 4, 3))
    rotations = np.empty((n, 2, 4, 3, 3))
    self_depth, floor_depth = np.zeros(n), np.zeros(n)
    self_summary, floor_summary = {}, {}
    native_touch = np.zeros((n, 2), dtype=bool)
    foot_ids = set(probes.ravel().tolist())
    foot_map = {int(g): f for f, row in enumerate(probes) for g in row}
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        data.qvel[:] = 0.
        mj.mj_fwdPosition(model, data)
        centers[i] = data.geom_xpos[probes]
        rotations[i] = data.geom_xmat[probes].reshape(2, 4, 3, 3)
        contacts = [(int(data.contact[k].geom1), int(data.contact[k].geom2), float(data.contact[k].dist)) for k in range(data.ncon)]
        for g1, g2, dist in contacts:
            if floor in (g1, g2) and dist <= 0:
                other = g2 if g1 == floor else g1
                if other in foot_map:
                    native_touch[i, foot_map[other]] = True
        a, b = penetration_pairs(contacts, model.geom_bodyid, floor, foot_ids, args.collision_tol)
        update_pairs(self_summary, a, i)
        update_pairs(floor_summary, b, i)
        self_depth[i], floor_depth[i] = max(a.values(), default=0.), max(b.values(), default=0.)
    metrics = foot_metrics(centers, rotations, radii, ground_z, fps, args.contact_height, args.vertical_speed)
    feet = summarize_feet(metrics, fps, args.penetration_tol, args.slip_speed)
    joint_report, joint_bad = joint_diagnostics(ref, model, mj, qpos, args.joint_tol, args.deployment_info)
    body_name = lambda b: mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or str(b)
    for i, f in enumerate(feet):
        f.update(native_touch_fraction=float(native_touch[:, i].mean()), probe_ids=probes[i].tolist(),
                 probe_radius_m=radii[i].tolist(), probe_body_positions_m=model.geom_pos[probes[i]].tolist())
    report = dict(schema='humanoidil_motion_quality_v1', reference=str(path), reference_sha256=sha256(path),
                  model=str(args.model), model_sha256=model_hash, mujoco_version=mj.__version__,
                  frames=n, fps=fps, duration_s=(n-1)/fps, ground_z_m=ground_z, physics_validated=False,
                  thresholds=dict(contact_height_m=args.contact_height, vertical_speed_m_s=args.vertical_speed,
                                  penetration_m=args.penetration_tol, slip_speed_m_s=args.slip_speed,
                                  collision_depth_m=args.collision_tol, joint_limit_rad=args.joint_tol),
                  feet=dict(zip(FOOT_NAMES, feet)), joints=joint_report,
                  collision=dict(self_collision_frames=int((self_depth > 0).sum()), nonfoot_floor_frames=int((floor_depth > 0).sum()),
                                 max_self_depth_above_threshold_m=float(self_depth.max()), max_nonfoot_floor_depth_above_threshold_m=float(floor_depth.max()),
                                 self_pairs=[dict(bodies=[body_name(b) for b in pair], **row) for pair, row in sorted(self_summary.items())],
                                 nonfoot_floor_bodies=[dict(body=body_name(b), **row) for b, row in sorted(floor_summary.items())],
                                 native_filters=True, explicit_exclusions=int(model.nexclude), explicit_pairs=int(model.npair)),
                  notes=['Stance is a geometric candidate, not measured contact force.', 'Slip uses the same sphere material point across one interval; thresholds are heuristics.',
                         'Collision results depend on native collision filters and discrete samples.', 'No automatic repair or dynamic feasibility decision.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp)/'audit'
        out.mkdir()
        (out/'quality.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        np.savez_compressed(out/'quality.npz', fps=fps, foot_names=np.asarray(FOOT_NAMES), probe_ids=probes,
                            centers_w=centers, **metrics, native_touch=native_touch,
                            self_collision_depth=self_depth, nonfoot_floor_depth=floor_depth, joint_limit_violation=joint_bad)
        with (out/'frames.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['frame', 'time_s', 'left_clearance_m', 'right_clearance_m', 'left_near_ground', 'right_near_ground',
                             'left_native_touch', 'right_native_touch', 'self_depth_m', 'nonfoot_floor_depth_m', 'joint_limit_violation'])
            for i in range(n):
                writer.writerow([i, i/fps, *metrics['clearance'][i].min(axis=1), *metrics['near_ground'][i].any(axis=1).astype(int),
                                 *native_touch[i].astype(int), self_depth[i], floor_depth[i], int(joint_bad[i])])
        with (out/'intervals.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['start_frame', 'time_s', 'foot', 'probe_id', 'stance_candidate', 'slip_m_s', 'vertical_m_s'])
            for i in range(n-1):
                for f, name in enumerate(FOOT_NAMES):
                    for p, geom in enumerate(probes[f]):
                        writer.writerow([i, i/fps, name, geom, int(metrics['stance_interval'][i, f, p]),
                                         metrics['slip_speed'][i, f, p], metrics['vertical_speed'][i, f, p]])
        if args.plot:
            plot_quality(out/'quality.png', metrics, fps, args, self_depth, floor_depth)
        if args.output.exists():
            raise ValueError('Output directory appeared during audit')
        out.rename(args.output)
    print(json.dumps({k: v for k, v in report.items() if k != 'joints'}, indent=2, allow_nan=False))
    print(f'Joint limit violation frames: {joint_report["violation_frames"]}; saved {args.output}')


def plot_quality(path, m, fps, args, self_depth, floor_depth):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = np.arange(len(m['clearance']))/fps
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, layout='constrained')
    for i, name in enumerate(('Left', 'Right')):
        axes[0].plot(t, 1000*m['clearance'][:, i].min(axis=1), label=name)
        axes[1].step(t[:-1], m['stance_interval'][:, i].any(axis=1).astype(int)+1.2*i, where='post', label=name)
        # Mask swing; do not turn missing support into zero slip.
        support = m['stance_interval'][:, i]
        speeds = np.where(support, m['slip_speed'][:, i], -np.inf).max(axis=1)
        speeds[~support.any(axis=1)] = np.nan
        axes[2].plot(t[:-1], speeds, label=name)
    axes[0].axhline(0, color='gray', linewidth=.8)
    axes[0].axhline(1000*args.contact_height, linestyle='--', color='gray')
    axes[0].axhline(-1000*args.penetration_tol, linestyle=':', color='gray')
    axes[0].set_ylabel('Clearance (mm)')
    axes[1].set_yticks([0, 1, 1.2, 2.2], ['L off', 'L on', 'R off', 'R on'])
    axes[1].set_ylabel('Candidate stance')
    axes[2].axhline(args.slip_speed, linestyle='--', color='gray')
    axes[2].set_ylabel('Max support slip (m/s)')
    axes[3].plot(t, 1000*self_depth, label='Self')
    axes[3].plot(t, 1000*floor_depth, label='Non-foot ground')
    axes[3].set_ylabel('Overlap (mm)')
    axes[3].set_xlabel('Reference time (s)')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(loc='upper right')
    fig.suptitle('G1 kinematic motion quality | no dynamics')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New audit directory')
    p.add_argument('--deployment-info', type=Path, help='Optional G1 metadata for joint velocity limits')
    p.add_argument('--contact-height', type=float, default=.02, help='Candidate support clearance, m')
    p.add_argument('--vertical-speed', type=float, default=.2, help='Candidate support vertical speed, m/s')
    p.add_argument('--penetration-tol', type=float, default=.005, help='Foot penetration reporting threshold, m')
    p.add_argument('--slip-speed', type=float, default=.05, help='Support slip reporting threshold, m/s')
    p.add_argument('--collision-tol', type=float, default=.002, help='Native collision penetration threshold, m')
    p.add_argument('--joint-tol', type=float, default=1e-5, help='Joint limit tolerance, rad')
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()
    thresholds = [args.contact_height, args.vertical_speed, args.penetration_tol, args.slip_speed, args.collision_tol, args.joint_tol]
    if not np.isfinite(thresholds).all() or min(thresholds) <= 0:
        p.error('Thresholds must be finite and positive')
    if args.output.exists() or not args.model.is_file():
        p.error('Use an existing MJCF and a fresh output directory')
    run(args)


if __name__ == '__main__':
    main()

# M2 — Geometry-aware motion quality audit

The audit is a read-only, kinematic diagnostic for the pinned GMR G1 29-DoF MJCF. It complements the existing `audit.json` (joint speeds, limits and IK residuals) and cross-simulator FK test. It does **not** estimate contact forces, repair trajectories, label guaranteed contacts, or certify physical feasibility. Do not overwrite the existing reference or `audit.json`.

## Run locally or on GCP

Use the same GMR MJCF as retargeting (revision `25f56db79ac411258b377b6d4ccba0c8ff3372ac`). No Isaac Lab, GMR Python library, GL context or GPU is required. On a GCP host with the GMR venv activated, use its model path, e.g. `~/workspace/GMR/assets/unitree_g1/g1_mocap_29dof.xml`. On the laptop, use the sibling GMR checkout. Run from HumanoidIL root:

```bash
python -m pip install numpy scipy mujoco matplotlib
python -m unittest discover -s tests -p test_motion_quality.py -v
python -m humanoid_il.scripts.motion.audit_motion \
    --motion datasets/motion/retargeted/g1_walk_smoke \
    --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
    --deployment-info deployment_info.json \
    --output outputs/motion/audit_g1_walk_smoke --plot
```

`--deployment-info` is optional; omit it if the file is not available. Without it, joint positions and segment speeds are still reported, but no velocity-limit comparison is made. Use a new output directory for every run. Repeat on a longer clip (e.g. `g1_walk_20s`) and compare against the synchronized video. Do not infer a walking gait from the nearly stationary 90-source-frame smoke clip.

## 1. Configuration, collision geometry and forward kinematics

The floating-base reference has 36 generalized positions: 3 base translations, 4 quaternion components (wxyz), and 29 hinge angles. These describe pose, not normalized PD actions. The tangent space has 35 velocities (3 linear, 3 angular and 29 hinge velocities). Use the existing named joint mapping from `play_mujoco.py` to assemble qpos. At each reference frame set qpos, clear qvel, and call `mj_fwdPosition` to update kinematics and collision data without integrating dynamics. The saved model XML hash is checked if available; it does not cover external mesh files. Use the original checkout and meshes.

The original GMR model has four 5 mm radius collision spheres on each ankle-roll link: near x=-0.05 m (heel) and x=0.12 m (toe), with lateral offsets around 0.025–0.03 m and z=-0.03 m in the link frame. The visual mesh has disabled collision masks. The code discovers actual sphere IDs, positions and radii, checks the collision masks against the floor, and rejects unsupported layouts. It requires a horizontal world-attached plane named `floor`. The ground height comes from the plane pose, not a hardcoded zero. This model-specific representation is intentional: a different robot with box or mesh soles needs a different support calculation.

For a probe with local center r_B, the world center is c_W = p_WB + R_WB r_B. MuJoCo exposes this directly via `geom_xpos`; `geom_xmat` provides the rotation of the geom. The minimum signed sphere-to-plane clearance is h = c_z - radius - z_ground. Positive means above the plane, negative means overlap. Foot clearance is the minimum across its four probes. Maximum penetration is max(0, -min(h)). The probe spheres are a collision approximation, not a guarantee that the visual mesh or real sole is clear.

## 2. Candidate stance and foot sliding

Contact cannot be uniquely inferred from poses alone. A foot can be close to the floor but unloaded, or penetrating because retargeting is imperfect. We first mark a probe near ground if h <= height tolerance. For each interval between consecutive frames, it is a candidate support probe if both endpoint clearances are near ground and |h_next - h_now| / dt <= vertical speed tolerance. Horizontal speed is deliberately not part of the stance gate; using it would censor the sliding we want to measure. Severe penetration can still satisfy the gate and is separately reported. Heel-to-toe rollover is handled by tracking the individual probes; at least one persistent support probe is required for a foot-level candidate interval. Candidate contact can miss rapid transitions and can overlabel hovering; it is not training ground truth. No temporal hysteresis or force inference is applied.

For a sphere, the lowest point in world coordinates at t is b(t) = c(t) - r e_z. Differencing lowest points alone measures center translation and misses rotational motion of the material surface. For a better slip proxy, compute the corresponding fixed material point in the geom frame u = R(t)^T(-r e_z). At t+dt its position is c(t+dt) + R(t+dt) u. Horizontal slip speed is the norm of the horizontal displacement of this same point divided by dt. In the infinitesimal limit, the point velocity is v_c + omega × (-r e_z), with the angular velocity expressed in world axes. This approximates the contact-point tangential velocity (or J_p(q) v). It is a finite-difference proxy and is subject to sampling error; the support point may change inside the interval. No velocity is inferred from the cleared simulator qvel.

RMS slip is sqrt(mean(v_slip^2)) over candidate probe intervals only. P95 and max use the same mask. The foot-level sliding fraction is the number of candidate foot intervals with at least one probe exceeding slip tolerance divided by the number of candidate foot intervals. Candidate time is interval count / fps, not measured contact duration. If no candidate intervals exist, slip statistics are JSON null, not zero. The plot shows the maximum valid probe speed for each foot, with swing intervals masked out. Native sphere-floor contact distances <= 0 are also recorded independently, for comparison with the near-ground heuristic; they are not physical load measurements.

## 3. Collision and joint constraints

MuJoCo reports signed contact distances in `data.contact`. Negative distance indicates penetration for the collision pair, not necessarily a force or impact. Positive margin contacts do not count as penetrations. The audit records self-body and non-foot floor overlap separately, aggregates multiple geometry contacts on the same body pair to the deepest overlap in each frame, and records pair frame counts and worst frame index. It uses native masks, explicit excludes, adjacency filters and collision algorithms; it cannot detect pairs filtered out by the model or tunnelling between sampled poses. Some overlaps may be expected in an approximate model or deliberate hand/knee ground contacts in a recovery motion. Inspect pairs before judging a clip. Geometry is not modified to force more collisions.

For each limited hinge, limit excess = max(0, q_min-q, q-q_max). Segment speed = |q_next-q|/dt detects jumps that central-difference velocities can hide. Optional deployment velocity bounds are reordered by joint name. These are nominal limits, not a torque-speed envelope, and the GMR ranges may differ from the actual Isaac USD or hardware limits. Verify before using as hard termination criteria.

## 4. Output and initial interpretation

- `quality.json`: thresholds, provenance, foot and joint summary, body collision pairs, worst frames. Native overlap depths are thresholded (zero means no reported event above tolerance, not necessarily zero geometric overlap).
- `quality.npz`: per-frame probe center/clearance/near-ground masks `[T,2,4]` (centers add xyz); native touch `[T,2]`; per-interval stance, vertical speed and slip `[T-1,2,4]`; collision depths and joint violations `[T]`. Foot order is left, right. Arrays are pickle-free.
- `frames.csv`: per-frame foot minima, native and candidate flags, collision and joint violation values.
- `intervals.csv`: one row per sphere per interval, with stance mask and raw slip/vertical speed. Use the mask when calculating stance statistics.
- `quality.png`: optional diagnostic plot of clearance, candidate stance, support slip and other collisions.

Initial heuristics (SI units): `--contact-height .02`, `--vertical-speed .2`, `--penetration-tol .005`, `--slip-speed .05`, `--collision-tol .002`, `--joint-tol 1e-5`. These are not validated acceptance criteria. Inspect sensitivity to e.g. 10/20/30 mm support thresholds and 0.03/0.05/0.1 m/s slip thresholds. A clip with both feet hovering or persistent penetration can produce misleading candidate masks. Large slip with persistent near-ground clearance points to an inconsistency; do not automatically fix it by moving the root, since that changes other body targets. For walking, inspect alternating support and double-support timing, root travel and foot swing in the video. For a jump, flight is intentional; for a fall/recovery, non-foot ground contact may be intentional. Keep reports under `outputs/`, not in the dataset or Git.

## 5. Connection to M3 whole-body tracking

For generalized velocity v, a contact point velocity is J_c(q)v. Rigid stationary stance ideally has J_c v = 0 and no interpenetration; normal contact requires nonnegative normal force and friction constrains tangential force (||lambda_t|| <= mu lambda_n in the Coulomb cone). For unilateral rigid contact, h >= 0, lambda_n >= 0 and h lambda_n = 0. In a floating-base system M(q) v_dot + h_dyn(q,v) = S^T tau + J_c^T lambda. The unactuated base cannot be independently commanded by joint torques. A kinematic reference satisfying geometry still may demand impossible forces, torques, friction or balance. Those need actual dynamics/physics rollouts.

In M3 start with pose tracking plus a stance-slip penalty gated by actual simulated contact force (threshold/debounce) rather than assuming the offline heuristic is ground truth. Use ground-relative point velocities or the simulator's appropriate foot velocity proxy, not base-frame velocities. A contact schedule tracking reward can be added after validating the estimated reference schedule and deciding how to handle terrain and timing errors. Collision penalties should target unwanted contacts, with exceptions for recovery or kneeling. Joint penalties should use the actual training asset limits. Avoid using a reference penalty that forces the robot through the ground just to match a faulty target.

## Validation

Six pure numerical tests pass (stationary/sliding, penetration/no support, vertical gating and same-probe persistence, rotational surface motion, collision pair deduplication and invalid shapes). The synthetic native sphere-plane test is skipped without MuJoCo; run it locally and then audit the actual G1. The audit is not a replacement for the Isaac/MuJoCo FK cross-check. The end-to-end actual G1 audit has not been run in the packaging environment.

References: GMR model https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/assets/unitree_g1/g1_mocap_29dof.xml ; MuJoCo collision computation https://mujoco.readthedocs.io/en/stable/computation.html ; geometry XML https://mujoco.readthedocs.io/en/stable/XMLreference.html .

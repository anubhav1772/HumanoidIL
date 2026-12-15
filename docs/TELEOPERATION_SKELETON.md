# M4.3 — Calibrated human skeleton reconstruction

This offline stage consumes M4.1 pose-only NPZ files and the M4.2 operator calibration JSON. It does not modify recordings, train a policy, or require GMR. Run from the repository root in the teleop environment.

```bash
python -m unittest discover -s tests -p 'test_teleoperation*.py' -v
python -m humanoid_il.scripts.teleoperation.reconstruct_skeleton \
    --motion outputs/teleoperation/calibration_standing_v2.npz \
    --calibration outputs/teleoperation/operator_calibration.json \
    --output outputs/teleoperation/skeleton_standing
python -m humanoid_il.scripts.teleoperation.reconstruct_skeleton \
    --motion outputs/teleoperation/full_test.npz \
    --calibration outputs/teleoperation/operator_calibration.json \
    --output outputs/teleoperation/skeleton_motion
python -m humanoid_il.scripts.teleoperation.replay_skeleton \
    --motion outputs/teleoperation/skeleton_motion --show-axes
```

Use new output directories on each run. Replay requires Matplotlib; optional axes require SciPy. Playback uses the median sample interval, while the NPZ retains original timestamps.

## Geometry and output contract

The fixed calibration rotation maps hip-centered estimator landmarks to neutral X-forward, Y-left, Z-up. It is not recomputed per frame. Correct hips and shoulders symmetrically around their respective centers; fix torso midpoint separation from the standing neutral landmarks. Each limb chain uses the measured segment direction and the calibrated standing length, propagated from the corrected proximal landmark. Feet use a heel-to-toe axis and the ankle to estimate orientation, with calibrated rigid offsets. Optional hand landmarks follow the corrected wrist but are not length-constrained; face landmarks are not reconstructed.

Pelvis and torso frames use the corresponding lateral axis and torso-up hint. Limb local X points proximal-to-distal; the remaining axes use minimum-rotation transport from a neutral reference and the preceding valid frame. This is a twist convention, not measured anatomical axial rotation. Foot local X points heel-to-toe, Z is the perpendicular component toward the ankle. All rotations are local-to-neutral, wxyz, sign-aligned over time. They are not BVH/SMPL or GMR target frames. Missing/degenerate inputs invalidate dependent chain targets (NaN with masks); no stale positions or interpolation. Twist transport restarts from neutral after a missing frame; sign continuity does not prevent real angular jumps. Pelvis translation is intentionally zero; no global root or ground plane is recovered.

`skeleton.npz`: `raw_landmarks_m`, `corrected_landmarks_m` (N,33,3); `raw_valid`, `corrected_valid` (N,33); `segment_pos_m` (N,12,3), `segment_quat_wxyz` (N,12,4), `segment_valid` (N,12); names and original timestamps. Segment origins: pelvis hip midpoint, torso shoulder midpoint, limbs proximal joint, feet ankle. `diagnostics.json` records source hashes, validity, raw length MAE relative to calibration, corrected max length error, adjacent valid rotation step p95 (degrees, not angular speed). A small corrected length error demonstrates constraint enforcement, not anatomical accuracy. No temporal filter yet. Do not feed missing targets or proxy rotations directly into GMR without a mapping and a dropout policy.

Acceptance: check near-zero corrected length error for valid bones, all expected segments valid on the clean calibrations, plausible raw/corrected replay, and finite unit quaternions on valid targets. Dynamic recordings may contain missing chains; inspect rather than conceal them. No absolute pose accuracy, dynamic feasibility, or simulator validation is claimed.

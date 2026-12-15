# M4.5 — Recorded MediaPipe motion to G1 with GMR

This is an offline kinematic baseline, not a physics controller. Use the pinned GMR revision `25f56db79ac411258b377b6d4ccba0c8ff3372ac` in its own environment. The adapter registers a custom configuration in memory; it never changes GMR source files or its BVH configuration. No webcam is required. Install `daqp` if unavailable in the GMR environment.

The human segment direction is mapped to a robot-scale endpoint using the Euclidean distance between the corresponding G1 link origins in nominal forward kinematics. Pelvis, torso and foot orientation targets are relative to the calibrated neutral orientation and mapped to nominal robot orientations. Elbow, wrist and knee targets are position-only; the proxy limb twist is intentionally not used. These approximations are not anatomical ground truth. Weights are provisional. No palm orientation or finger tracking is attempted. Root horizontal position is anchored, with a heuristic lowest-ankle vertical offset relative to the mapped neutral posture (or `--root-height fixed`). This is not measured global translation, floor alignment or contact estimation.

## Commands

From the HumanoidIL root, activate `../GMR/.venv/bin/activate` after installing GMR. Run the tests in the teleop environment before switching. Use a fresh output path for every run.

```bash
python -m humanoid_il.scripts.teleoperation.retarget_recording \
    --motion outputs/teleoperation/filtered_standing \
    --calibration outputs/teleoperation/operator_calibration.json \
    --output outputs/teleoperation/gmr_standing
python -m humanoid_il.scripts.teleoperation.retarget_recording \
    --motion outputs/teleoperation/filtered_tpose \
    --calibration outputs/teleoperation/operator_calibration.json \
    --output outputs/teleoperation/gmr_tpose
python -m humanoid_il.scripts.teleoperation.retarget_recording \
    --motion outputs/teleoperation/recovered_motion_v2 \
    --calibration outputs/teleoperation/operator_calibration.json \
    --output outputs/teleoperation/gmr_motion_v2 --list-only
python -m humanoid_il.scripts.teleoperation.retarget_recording \
    --motion outputs/teleoperation/recovered_motion_v2 \
    --calibration outputs/teleoperation/operator_calibration.json \
    --output outputs/teleoperation/gmr_motion_v2 --all-clips
python -m humanoid_il.scripts.teleoperation.play_retargeted \
    --motion outputs/teleoperation/gmr_motion_v2/clip_000 \
    --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml
```

`filtered_motion_v2` is also accepted without arm recovery. Default: longest valid contiguous interval, at least 15 frames. `--all-clips` processes all qualifying intervals separately with independent IK state; no interpolation across gaps or restart boundaries. `--measured-only` requires status=1 for all segments (available recovered/limited targets otherwise accepted). `--list-only` needs only the NumPy environment and writes nothing; `--output` is syntactically required but ignored in that mode. The source timestamps are retained; there is no conversion to 50 Hz yet. Each clip has `retargeted.npz` (native GMR qpos order, names, source frame indices, timestamps, segment status), and root diagnostics include IK weighted errors, link position errors, joint speed and joint-limit checks. Outputs are not the M2 reference format and cannot be used by the PPO policy as-is.

Playback uses `mj_forward`, not `mj_step`; no physics, PD, contacts or collision validation. Check standing, T-pose and then dynamic clips; reject unnatural arm configurations, excessive joint speeds, ground penetration and collisions. Joint-speed limits are not enforced per output frame. For next milestone, refine targets, audit contact/collision, export named 50 Hz references for individual continuous intervals and validate before physics control. Actual pinned GMR solver and viewer were not executed in the packaging environment; 32 NumPy unit tests (five adapter-specific) passed.

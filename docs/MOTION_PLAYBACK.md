# M2 — G1 USD kinematic reference playback

Prerequisite: a completed `g1_walk_smoke` clip (reference.npz and skeletons.npz), and the existing Isaac Lab 3.0 Docker environment. No GMR installation is needed inside Docker. The repository and datasets must be mounted inside the container.

The script loads the existing G1 USD configuration in a minimal scene, with no RL environment, policy, command generator or randomization. It writes the root pose and joint positions, calls `sim.forward()` without physics integration, and compares readback and named body-frame origins against the MuJoCo reference. The first frame's identity root orientation determines the Isaac tensor quaternion convention; the stored reference is always wxyz. The script does not clip, repair, or remove trajectory frames. No reference velocities are applied. This stage cannot establish balance, foot contacts, ground penetration, self-collision or dynamic feasibility.

## Test and run

Inside Docker, from the mounted HumanoidIL repository root:

```bash
source /opt/isaaclab-venv/bin/activate
PY=/opt/isaaclab-venv/bin/python
LAB=/workspace/isaaclab/isaaclab.sh
$PY -m unittest discover -s tests -p test_motion_playback.py -v
$LAB -p -m humanoid_il.scripts.motion.play_reference \
    --motion datasets/motion/retargeted/g1_walk_smoke \
    --output outputs/motion/g1_walk_isaac_fk \
    --visualizer none
```

Optional diagnostic video test with a fresh output (omit `--visualizer none`). **Known issue:** on the tested Isaac Lab 3.0 / Isaac Sim 6.2 setup, kinematic-only Kit recordings showed a static robot despite correct tensor readback and FK. Use [MuJoCo playback](MUJOCO_PLAYBACK.md) for mesh animation instead.

```bash
$LAB -p -m humanoid_il.scripts.motion.play_reference \
    --motion datasets/motion/retargeted/g1_walk_smoke \
    --output outputs/motion/g1_walk_isaac_video \
    --record-video --video-stride 2
```

The recording uses the same headless Kit VideoRecorder API as `play_bc.py`. Rendering without physics stepping requires runtime verification on the installed Isaac Lab revision. If rendering fails or produces stale frames, keep the numeric FK smoke test as a separate result; do not substitute a physics rollout as a kinematic FK check. If the camera is not satisfactory, adjust the camera offset in the script. The video is saved under `videos/reference_0000.mp4`; at 50 Hz and stride 2, playback is 25 FPS.

## Outputs

- `run.json`: run status, matched/unmatched body names, reference and skeleton hashes, quaternion order, zero physics steps.
- `metrics.json`: max pose/joint readback errors and body-origin RMSE/max deviation from MuJoCo, per body and globally.
- `fk_comparison.npz`: matched named body positions, same world-coordinate convention and sample cadence.
- `videos/reference_0000.mp4`: optional mesh rendering.

Readback errors above 1e-3 m/rad fail immediately. The default FK max-deviation tolerance is 0.02 m (diagnostic heuristic, not a calibrated acceptance criterion). `--strict-fk` turns that tolerance into a failure condition. Different link-frame offsets or robot-model geometry can cause discrepancies despite correct joint write/readback; inspect per-body errors rather than assuming retargeting failed. There is no alignment fit; only the Isaac environment origin is removed for comparison. The minimum matched body set includes pelvis, torso, both ankle-roll and wrist-roll links.

After this test, implement geometry-aware foot clearance, penetration, stance/sliding and collision diagnostics before batch processing and M3 reference tracking. Link origins are not sole contact points. Do not infer contact from ankle height alone.

## Observed validation

On the GCP smoke test (149 frames, 50 Hz), 34 matched body origins had RMSE 4.865e-7 m and maximum deviation 1.720e-6 m. Maximum joint-position write/readback error was zero. The run used no physics integration; `physics_validated=false`. This validates pose reproduction for the tested clip, not dynamic feasibility or the fidelity of the rendered Kit frames.

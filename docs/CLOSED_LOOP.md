# HumanoidIL — closed-loop playback (G1)

## Purpose

Evaluate the E1 checkpoint inside the same simulator used for expert collection, before scaling the BC dataset. This is simulation playback with basic diagnostics, not a complete locomotion benchmark or a hardware safety assessment. The trained model, expert, action transformation, reward implementation and original observation history are unchanged. The two small existing-file changes add optional visualizer configuration and fixed velocity commands; neither changes the default collection configuration.

## Installation

From the repository root, check `git status` and back up any local changes. Extract the ZIP (its paths are repository-relative), then apply the two existing-file changes:

```bash
unzip -o humanoidil_closed_loop.zip -d .
git apply --check enable_visualizer.patch
git apply enable_visualizer.patch
python -m unittest discover -s tests -p 'test_closed_loop.py' -v
```

If `git apply --check` fails, inspect the changed source before applying the two hunks manually. Do not force an incompatible patch. This patch was written against the current main-branch `expert_env.py` and `base_env.py` as inspected on Dec 9, 2026. The script uses the existing AppLauncher compatibility interface and Isaac Lab 3.0 video recorder. No new package is required for headless rollout. Video requires the installed Isaac Lab video extra (`moviepy<2` on the inspected 3.0 implementation).

## 1. Headless smoke test

```bash
python -m humanoid_il.scripts.bc.play_bc \
    --checkpoint outputs/bc/g1_bc_102400/checkpoints/best.pt \
    --output outputs/closed_loop/e1_smoke \
    --num_envs 4 --steps 200 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 --visualizer none
```

The checkpoint's architecture and normalization buffers are restored by the same function used for offline evaluation. The script validates dimensions, joint orders, policy timestep, history length and action scale against the training contract. It never refits normalization or manually assembles policy observations. The full stored observation semantics and the environment source revision are not authenticated by these checks alone.

## 2. Record the student on GCP

```bash
python -m humanoid_il.scripts.bc.play_bc \
    --checkpoint outputs/bc/g1_bc_102400/checkpoints/best.pt \
    --output outputs/closed_loop/e1_walk \
    --num_envs 1 --steps 1000 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 \
    --record-video --video-steps 500 --video-stride 2
```

Omit `--visualizer` and `--viz` for recording: the script explicitly configures a headless Kit visualizer. It enables camera rendering before launching, follows the robot, and calls the native `VideoRecorder.step()` once per policy step during capture. It skips five initial steps, captures 500 policy steps at stride 2 (250 frames, about 25 fps for the 50 Hz policy), and closes the recorder. The rollout continues for the full 1000 steps. `--video-steps 1000` requires at least `--steps 1005`. Output is `videos/student_0000.mp4`. File existence and nonzero size are checked, but this is not a visual-content check. The recorder implementation buffers frames in memory, so keep recordings short initially. This is a custom environment, not a Gymnasium video wrapper. The official Isaac Lab 3.0 recorder guide: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/record_video.html

## 3. Matched expert reference

```bash
python -m humanoid_il.scripts.bc.play_bc \
    --policy expert --checkpoint checkpoints/g1/expert/policy.pt \
    --output outputs/closed_loop/expert_walk \
    --num_envs 1 --steps 1000 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 \
    --record-video --video-steps 500 --video-stride 2
```

The teacher is loaded as the original TorchScript expert, without adding a student normalizer. Compare `expert_0000.mp4` and `student_0000.mp4` along with the metrics. Check the expert checkpoint SHA-256 in its run.json against the student's `expert_training_checkpoint_sha256` to verify reference identity. Same seed and configuration are a matched protocol, not a guarantee of identical random draws after policies encounter different resets or trajectories. A single rollout is not statistically representative.

Fixed command mode sets the selected x/y/yaw ranges to a single value, disables heading-derived yaw and standing overrides, and leaves whole-body targets sampled as before. Use commands inside the original configured ranges. Omit `--velocity` to evaluate the original sampled velocity commands. `--clean` disables observation noise, pushes and joint-reset randomization, but not every source of domain randomization.

## 4. Outputs and interpretation

Each invocation requires a fresh output directory. `run.json` records the checkpoint hash, seed, runtime contract, selected command and status. Once the rollout starts, `metrics.json`, `steps.csv` and `episodes.csv` are saved even on a rollout exception when possible. The MP4 is optional. A render failure is reported rather than silently counted as a successful video.

- `mean_step_reward`: sum of the environment's returned rewards divided by number of transitions. No extra timestep scaling is applied.
- `timeout_count`, `premature_count`: current `time_out_buf` and `done` flags, as in expert collection. Timeout fraction among completed episodes is not a failure probability, and unfinished episodes are recorded separately. A short run may have zero completed episodes.
- `planar_velocity_rmse`: sqrt(mean((vx-vx_cmd)^2+(vy-vy_cmd)^2)), using the unscaled root body-frame velocity and command at the same pre-action instant. `yaw_rate_rmse` uses body-frame z angular velocity. These are descriptive tracking errors, not necessarily the exact yaw/world-frame reward definitions.
- `raw_action_delta_rms`: sqrt(mean((a_t-a_(t-1))^2)) over valid same-episode pairs and joints. Reset boundaries are excluded. This is raw policy command variation per step, not measured motor motion or torque.
- `max_raw_action`, `action_limit_exceedances`: report unclipped outputs and count transitions with at least one joint above the configured clip limit. No extra clipping or action scaling is added by this script; the original environment applies its usual action delay, clipping and PD target scaling. An extreme finite action is logged, not silently removed or treated as a physical-limit check.

Use the initial visualization to check obvious balance, stepping, turning, arm motion and repeated resets. Then evaluate multiple seeds, original command sampling and disturbances. The first release does not measure hand/torso tracking, contact quality, joint-limit violations or latency; those require explicit definitions and additional instrumentation. It does not upload videos or metrics to W&B. The test dataset is not used by playback.

## Verification status

Three CPU tests cover episode and timeout accounting, tracking errors, reset-aware action differences, CSV output, invalid inputs, and runtime contract mismatches. Python syntax and patch parsing checked locally. Isaac Lab/CUDA, actual G1 rollout and video capture remain untested in the assistant environment. The GCP smoke test is the first simulator-level verification.

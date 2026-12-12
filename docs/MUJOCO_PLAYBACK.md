# Local kinematic mesh playback

Requires the M2 motion reference module, a local desktop, NumPy, SciPy and MuJoCo.
The original GMR G1 MJCF and its mesh dependencies must be available. Use the same
GMR checkout as the source retargeter. No Isaac Lab installation is required.

Clone the exact GMR revision alongside HumanoidIL if you do not already have it (the local model assets do not require `uv sync`):

```bash
cd ~/Github
git clone https://github.com/YanjieZe/GMR.git
git -C GMR checkout 25f56db79ac411258b377b6d4ccba0c8ff3372ac
cd HumanoidIL
```

Transfer the full generated clip directory privately from GCP. See [host setup and retargeting](MOTION_RETARGETING.md) and the [README transfer example](../README.md#quick-start-human-motion-retargeting). From the HumanoidIL repository root, in a Python virtual environment:

```bash
python -m pip install numpy scipy mujoco
python -m unittest discover -s tests -p test_mujoco_playback_layout.py -v
python -m humanoid_il.scripts.motion.play_mujoco --motion datasets/motion/retargeted/g1_walk_smoke --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml --check-only
python -m humanoid_il.scripts.motion.play_mujoco --motion datasets/motion/retargeted/g1_walk_smoke --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml --speed 0.5
```

The input may be a directory containing `reference.npz` and optional `skeletons.npz`,
or the NPZ path itself. Transfer those separately from Git (LAFAN1 licence).
The viewer loops by default; `--once` exits at the end; `--fixed-camera` disables
root following. The timing is wall-clock based and may skip frames on slow displays.
It assigns root pose and joint positions by name, calls `mj_forward` and then
synchronizes the viewer. No physics step or controller is used. If a skeleton is
present the script validates the model's FK before playback. This does not establish
physical feasibility. `--check-only` does not initialize an OpenGL viewer.

Interactive playback was verified on a local Ubuntu desktop for the 149-frame, 50 Hz smoke test. FK RMSE was 1.382e-7 m (max 2.686e-7 m). The mapping regression test uses a stub model to verify ordering; other model revisions and GL backends may behave differently.

## Offline video recording

Install `imageio[ffmpeg]` in the same local environment.

```bash
python -m pip install 'imageio[ffmpeg]'
python -m humanoid_il.scripts.motion.play_mujoco --motion datasets/motion/retargeted/g1_walk_10s --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml --record-video outputs/motion/g1_walk_10s.mp4
```

`--record-video` exports one pass at 25 FPS by default, independent of render speed.
Use `--video-fps 50`, `--width 1280 --height 720`, `--camera-distance 2.5`,
`--fixed-camera` or `--speed 0.5` to customize. The default camera follows the root.
The floor tint and lighting are changed in memory for recording only. Requires a working
MuJoCo offscreen OpenGL context (GLFW on desktop; EGL if supported for headless use).
For synchronized human-skeleton/G1 mesh recording, see [MOTION_COMPARISON.md](MOTION_COMPARISON.md). Do not publish LAFAN1-derived videos
without checking permission under the dataset's CC BY-NC-ND 4.0 licence.

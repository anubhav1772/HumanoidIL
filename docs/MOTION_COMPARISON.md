# Synchronized human/G1 video

Uses the existing `reference.npz` and `skeletons.npz` from the same retargeted clip. No GMR rerun, Isaac Lab, or physics integration is necessary. Requires the original GMR 29-DoF MJCF, its mesh dependencies and the `play_mujoco.py` module. See [local setup](MUJOCO_PLAYBACK.md) and [GCP retargeting](MOTION_RETARGETING.md).

```bash
python -m pip install numpy scipy mujoco matplotlib pillow 'imageio[ffmpeg]'
python -m unittest discover -s tests -p test_motion_comparison.py -v
python -m humanoid_il.scripts.motion.record_comparison \
    --motion datasets/motion/retargeted/g1_walk_20s \
    --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
    --output outputs/motion/g1_walk_comparison.mp4 \
    --label 'Walking | LAFAN1'
```

Both panels use the selected reference-frame timestamp: the robot is rendered from its exact stored configuration and the human global joint positions are linearly interpolated from the original capture rate. Cameras follow the pelvis horizontally in separate views; the human and robot are not scaled to identical height. The human skeleton is an illustration of the original positions, not an SMPL body surface. Displayed timestamps are source/reference time, not wall-clock render time. `--speed 0.5` exports slow motion. `--camera-distance` changes only the robot camera; the panels are not calibrated to identical pixel scale. Default 1280x720, 25 FPS. No input files or models are modified. FK positions are checked at every sampled robot frame against the original stored GMR FK (0.1 mm max tolerance).

On Linux desktop use the default MuJoCo GL backend. If context initialization fails in a headless session try `MUJOCO_GL=egl` before Python, or use `osmesa` if installed. No automatic fallback is performed. The output uses a temporary directory and is published only after successful recording.

LAFAN1: Ubisoft La Forge, Harvey et al., *Robust Motion In-Betweening* (SIGGRAPH 2020), https://github.com/ubisoft/ubisoft-laforge-animation-dataset, CC BY-NC-ND 4.0 https://creativecommons.org/licenses/by-nc-nd/4.0/. GMR: https://github.com/YanjieZe/GMR. The license does not itself authorize public sharing of adapted material. Keep LAFAN1-derived outputs private unless you have permission or another applicable legal basis. Use an appropriately licensed or self-recorded source for public videos. Do not commit raw motion files or generated reference arrays. The repository uses demonstration media separately from the data pipeline.

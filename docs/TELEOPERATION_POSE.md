# M4.1 — Local human pose acquisition

CPU MediaPipe Tasks baseline. No GMR or physics integration yet. Use a separate Python 3.12 environment; do not install these packages into Isaac Lab or GMR. From HumanoidIL root (requires uv):

```bash
uv venv --python 3.12 .venv/teleop
source .venv/teleop/bin/activate
uv pip install 'mediapipe==0.10.21' 'numpy<2' 'opencv-contrib-python==4.11.0.86'
mkdir -p outputs/teleoperation/models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task -o outputs/teleoperation/models/pose_landmarker_lite.task
python -m unittest discover -s tests -p test_teleoperation_pose.py -v
python -m humanoid_il.scripts.teleoperation.visualize_pose --camera 0 --model outputs/teleoperation/models/pose_landmarker_lite.task
```

Use `v4l2-ctl --list-devices` to identify your Logitech camera; install `v4l-utils` via apt if necessary. Exit with q, Escape, or Ctrl+C. Camera is not mirrored to preserve left/right correspondence. Recording is opt-in and contains no images.

```bash
python -m humanoid_il.scripts.teleoperation.visualize_pose --camera 0 --model outputs/teleoperation/models/pose_landmarker_lite.task --frames 300 --record outputs/teleoperation/lite_test.npz
```

For a second benchmark, substitute `full` for `lite` in the model download URL and filename, and use a fresh output path. Repeat under the same lighting and movements. The reported processing time includes color conversion and inference; it excludes camera capture, display, and end-to-end sensor latency. Observed FPS is the processed frame throughput. This first implementation is synchronous and does not guarantee low capture latency or avoid camera buffering. Test stationary full-body stance, slow arm raises, squats, turning and brief occlusion. Target 20–30 processed FPS and consistent detections; measure rather than assume.

NPZ contains 33 named image and hip-relative world landmarks, visibility/presence scores, timestamps, detection mask and processing times. Missing frames have NaN positions and zero scores, never copied stale poses. World landmarks are estimated metres relative to the hip midpoint, not global robot/world coordinates; confidence is not calibrated uncertainty. No human orientations are reconstructed. The future GMR adapter must establish axes, bone orientations and root translation explicitly. Recordings are kept under ignored outputs/; do not publish without consent. The recorder buffers rows in RAM; use bounded sessions (`--frames`) for now.

Next: skeleton calibration and reconstruction, confidence gating, temporal filtering, then GMR kinematic retargeting. No M1–M3 files are modified.

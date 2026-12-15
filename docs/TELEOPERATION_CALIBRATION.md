# M4.2a — Offline operator calibration

Requires only NumPy and the M4.1 `pose.py` module. No webcam, GMR, Isaac Lab or GPU needed.

```bash
python -m humanoid_il.scripts.teleoperation.calibrate \
    --standing outputs/teleoperation/calibration_standing_v2.npz \
    --tpose outputs/teleoperation/calibration_tpose_v2.npz \
    --output outputs/teleoperation/operator_calibration.json
```

The JSON stores a fixed neutral operator-relative frame, median standing bone lengths, neutral and T-pose landmark positions, confidence-based diagnostics and input hashes. The T-pose is a consistency check, not an anatomical ground truth or an orientation-offset solution. Lengths are not yet enforced. The frame uses the neutral torso and hip line as proxies for up and left; it is not an externally calibrated gravity or camera/world frame. Recalibrate if camera placement changes. `to_neutral` applies a fixed rotation to future hip-relative landmarks without canceling operator turns. It cannot recover absolute root translation. Low-confidence dynamic landmarks will require separate handling. Thresholds (0.7 confidence, 90% valid samples, 10% cross-pose length difference, 5% length CV) are provisional. Do not use the output as GMR input directly: segment rotations, GMR configuration, temporal filtering and root anchoring remain to be implemented.

```bash
python -m unittest discover -s tests -p test_teleoperation_calibration.py -v
```

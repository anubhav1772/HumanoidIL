# M4.4 — Causal filtering and bounded missing-landmark recovery

Use the original MediaPipe recording and existing calibration JSON. No camera, GMR, or new dependencies are needed. The filter centers observations at the hip midpoint, applies a per-landmark timestamp-aware exponential low-pass filter, then calls the M4.3 fixed-length reconstructor. This preserves calibrated bone lengths and avoids averaging quaternion components independently. Missing input is not fed back as a new measurement. Hold the last filtered landmark for at most `--max-hold-s` from the last valid measurement; after expiry return missing. Missing hips invalidate the entire new observation. A long outage resets the affected filter state at reacquisition; discontinuities remain possible. Default cutoff 3 Hz and hold 0.15 s are initial design choices, not tuned parameters. A zero hold disables gap recovery. Consecutive measurements with gaps over max(0.25 s, hold duration) reset the filter.

```bash
python -m humanoid_il.scripts.teleoperation.filter_skeleton \
    --motion outputs/teleoperation/full_test.npz \
    --calibration outputs/teleoperation/operator_calibration.json \
    --cutoff-hz 3 --max-hold-s 0.15 \
    --output outputs/teleoperation/filtered_motion
python -m humanoid_il.scripts.teleoperation.replay_skeleton --motion outputs/teleoperation/filtered_motion --show-axes
```

Run on standing and T-pose as well. Compare a smoothing-only run (`--max-hold-s 0`) and a lower cutoff (1.5 Hz) in separate output directories. Lower cutoff reduces responsiveness. In diagnostics, angular-speed P95 compares only identical adjacent pairs with baseline and current valid measurements, excluding held targets; rotation differences also depend on the path-dependent twist convention. Position RMS indicates variation around the median, not pure jitter for moving subjects. A held input can produce a changing segment pose as its other inputs move. The complete available fraction is not detection accuracy. Segment status 0=missing, 1=filtered current observations, 2=one or more held inputs. `segment_age_s` is the maximum age of required inputs. Missing target arrays remain NaN. Never pass missing or expired targets to IK; the future adapter must explicitly gate targets and define a fallback. The replay tool shows measured raw landmarks on the left and filtered/reconstructed landmarks on the right; it does not distinguish held targets visually. The NPZ preserves unfiltered reconstruction fields, status and age arrays for auditing. Global translation, anatomical axial twist, GMR-specific axes and physical feasibility remain unresolved.

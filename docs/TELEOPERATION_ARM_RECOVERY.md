# M4.4c — Parent-relative arm recovery

Run after `filter_skeleton` (M4.4), before GMR. No new dependencies or changes to earlier modules. Default 0.5 s maximum age since last measured segment and 240 deg/s local swing cap are engineering hypotheses, not anatomical or safety limits. Each arm follows its parent frame using the last emitted local orientation during a short dropout. Recover both upper arm and forearm independently, with dependency on the parent. Reconstruct elbow and wrist positions from calibrated lengths; optional hand markers are omitted while the forearm is unmeasured. Non-arm segments remain unchanged. The measured update uses the measured bone direction, not an anatomical twist estimate; minimum swing transport in the parent frame avoids arbitrary proxy twist jumps. Rate-limited tracking continues toward each newly measured direction, so it can introduce lag. The cap is not a world-space angular speed or a robot joint limit. After a long dropout the target is invalid; restart is explicit and downstream controller must not blindly resume.

```
python -m humanoid_il.scripts.teleoperation.recover_arms \
  --motion outputs/teleoperation/filtered_motion_v2 \
  --calibration outputs/teleoperation/operator_calibration.json \
  --output outputs/teleoperation/recovered_motion_v2 \
  --max-hold-s 0.5 --max-speed-deg-s 240
```

The output `skeleton.npz` is compatible with `replay_skeleton`. The raw observations and input segment status are retained. `segment_status`: 0 unavailable, 1 measured filtered direction (proxy rotation), 2 preexisting held landmarks (non-arm), 3 parent-relative recovered or inherited stale parent, 4 local swing rate-limited or inherited limited parent. `segment_restart` marks initialization/restart; `segment_local_swing_limited` records the actual local cap event. `segment_age_s` gives the age of stale inputs, not lag due to rate limiting. `diagnostics.json` includes matched measured angular speed comparisons, all-available output angular speeds and fixed length errors. Do not call availability observation accuracy or consider a held pose a demonstration of an unobserved human motion. Compare 0.25/0.5 s hold and 180/240/360 deg/s cap before choosing. Long gaps may require camera changes or a fallback; this module does not implement a safe robot fallback. No global root motion or physics validation.

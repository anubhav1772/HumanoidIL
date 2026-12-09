# Expert–student comparison

`humanoid_il.scripts.bc.compare_bc` is a CPU-side orchestration and post-processing command. It invokes the existing `play_bc.py` twice in separate Python processes; it does not load Isaac Sim itself or change either policy. The current scene, camera and whole-body command settings are inherited from playback. The two rollouts are sequential, not simultaneous.

## Requirements

- The existing working BC playback implementation and expert checkpoint.
- `ffmpeg` and `ffprobe` on PATH, with libx264, drawtext (and a Sans font), hstack, and palette filters for optional GIF output.
- W&B installed and authenticated for online logging. Use `--logger none` for local-only output or `--wandb-mode offline` for deferred sync.

## Record and compare

```bash
python -m humanoid_il.scripts.bc.compare_bc \
    --student-checkpoint outputs/bc/g1_bc_512000/checkpoints/best.pt \
    --output outputs/comparisons/e2_forward \
    --seed 2028 --clean --velocity 0.5 0.0 0.0 \
    --video-steps 1000 --video-stride 2 --logger wandb --gif
```

The default expert is `checkpoints/g1/expert/policy.pt`. The script records one environment per policy for `video_steps + 5` steps, allowing the existing recorder's five-step warmup. At 50 Hz with stride two, 1,000 capture steps produce 500 frames at 25 FPS. For random commands, use `--random-velocity`. `--gif-start` and `--gif-seconds` select a segment (default first six seconds, 960-pixel total width, 12 FPS). For a short two-second test, omit `--gif` or set `--gif-seconds 2`. The output directory must not already exist.

## Reuse two recordings

```bash
python -m humanoid_il.scripts.bc.compare_bc \
    --expert-run outputs/closed_loop/expert_walk_v2 \
    --student-run outputs/closed_loop/e1_long_walk_v2 \
    --output outputs/comparisons/e1_long_forward \
    --logger wandb --gif
```

Supply the actual playback output directories, not MP4 paths. Each directory must contain `run.json`, `metrics.json`, `steps.csv` and exactly one matching MP4 in `videos/`. In reuse mode, protocol metadata comes from those runs, not from the comparison CLI. The script checks complete runs, matching task/runtime contract, seed, clean flag, commands, simulation step counts and teacher checkpoint hash. It checks decoded frame counts, resolution and average frame rate before composition; the output is re-timed on a common constant-rate frame grid. Reuse assumes the source clips started capture at the same policy step because existing run metadata does not record video offset.

## Outputs

- `expert/`, `student/`: original playback records and video (new recording mode only).
- `comparison.mp4`: labeled panels, full resolution, matched frame count and FPS.
- `comparison.gif`: optional compact animation, single playback clock.
- `metrics.csv` / `comparison.json`: metrics and provenance, including nullable values when no episode completes. W&B run URL is recorded after upload.
- `report.html`: local browser report with video controls, metric table and forward/lateral/yaw tracking and error traces. Keep beside `comparison.mp4`.
- W&B evaluation run: combined MP4, numerical scalars and metric table. No automatic code or checkpoint upload.

## Scientific limitations

Matching seeds and settings is not equivalent to identical randomized trajectories. Commands may diverge after policy-dependent resets; the comparison is synchronized in elapsed video time, not gait phase. The script does not freeze whole-body commands or verify visual tracking or lighting. Metrics describe the entire one-environment rollout, including warmup; the video depicts the recorded interval. This is a qualitative diagnostic, not a substitute for the 128-environment benchmark. Preserve those benchmark outputs separately. If new recording fails, check the individual rollout directory and logs; once both runs are complete, reuse them with a new comparison output directory.

## Tests

```bash
python -m unittest discover -s tests -p 'test_compare_bc.py' -v
```

Four CPU tests cover protocol/teacher identity, playback command construction, HTML and missing metric handling, and video mismatch detection. FFmpeg composition and optional GIF generation were additionally exercised on the supplied 20-second expert and E1-long videos. The full Isaac Lab subprocess and W&B upload require a live GCP test.

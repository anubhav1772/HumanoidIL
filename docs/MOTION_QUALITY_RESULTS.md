# M2 — Motion quality results

## Scope

Four LAFAN1 walking-labelled sequences were retargeted to the GMR Unitree G1 29-DoF model, using up to the first 600 source frames per clip (999 reference frames at 50 Hz; 19.96 s between endpoints). This is a small descriptive benchmark, not a statistical evaluation of GMR or proof of physical feasibility. The source sequences can include standing, turning and other movements; a filename is not evidence of continuous forward walking.

The original `g1_walk_20s` bundle corresponds to the first sorted walking sequence (`walk1_subject1.bvh`) in the reported workflow. Verify its `metadata.json` source before relying on this mapping. No raw or retargeted motion arrays are distributed here.

## Reproduction

Run on the GCP Linux host in the GMR virtual environment (not the Isaac Lab Docker environment):

```bash
cd ~/workspace/HumanoidIL
source ~/workspace/GMR/.venv/bin/activate
python -c 'import mujoco; print(mujoco.__version__)'
```

Final comparison: MuJoCo 3.13.0, ground z = 0 m; model XML SHA-256 `85a25128d42ad3cc8dd071c089806a2773a59ee0689edcc646aeb0201ae8f4c8`. This hash covers the MJCF XML, not external meshes. Use the original GMR checkout and assets, as described in [retargeting](MOTION_RETARGETING.md). All audits use `deployment_info.json` velocity limits and the same thresholds:

| Parameter | Value |
|---|---:|
| Candidate contact height | 0.02 m |
| Candidate vertical speed | 0.2 m/s |
| Sliding threshold | 0.05 m/s |
| Foot penetration threshold | 0.005 m |
| Collision depth threshold | 0.002 m |
| Joint limit tolerance | 0.00001 rad |

For each existing reference, run `audit_motion` with a fresh output directory. Example:

```bash
python -m humanoid_il.scripts.motion.audit_motion \
    --motion datasets/motion/retargeted/g1_walk_20s \
    --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
    --deployment-info deployment_info.json \
    --output outputs/motion/audit_g1_walk1_subject1_v2 --plot
```

The final reported comparison was generated with:

```bash
python -m humanoid_il.scripts.motion.compare_quality \
    outputs/motion/audit_g1_walk1_subject1_v2 \
    outputs/motion/audit_g1_walk1_subject2 \
    outputs/motion/audit_g1_walk1_subject5 \
    outputs/motion/audit_g1_walk2_subject1 \
    --output outputs/motion/quality_comparison.md
```

Use a new output filename when repeating the comparison. The comparison utility rejects incompatible audit configurations by default. See [motion quality diagnostics](MOTION_QUALITY.md) for mathematical definitions.

## Results

| Metric | Walk1 S1 (`g1_walk_20s`) | Walk1 S2 | Walk1 S5 | Walk2 S1 |
|---|---:|---:|---:|---:|
| Duration (s) | 19.96 | 19.96 | 19.96 | 19.96 |
| Mean horizontal speed (m/s) | 0.430 | 0.167 | 0.816 | 0.431 |
| Horizontal path length (m) | 8.587 | 3.333 | 16.283 | 8.598 |
| Net horizontal displacement (m) | 0.700 | 0.557 | 0.408 | 1.354 |
| No candidate support | 50.0% | 15.8% | 83.6% | 44.3% |
| Single candidate support | 47.6% | 72.2% | 15.4% | 47.1% |
| Double candidate support | 2.4% | 11.9% | 1.0% | 8.6% |
| Native touching L/R | 0.0% / 0.0% | 0.6% / 0.8% | 0.0% / 0.0% | 0.0% / 0.0% |
| Min clearance L/R (mm) | 2.08 / 7.15 | -1.62 / -1.77 | 13.30 / 9.68 | 5.71 / 7.55 |
| Max penetration L/R (mm) | 0.00 / 0.00 | 1.62 / 1.77 | 0.00 / 0.00 | 0.00 / 0.00 |
| Sliding fraction L/R | 16.3% / 26.3% | 18.8% / 15.3% | 41.5% / 31.2% | 23.1% / 35.3% |
| RMS slip L/R (m/s) | 0.134 / 0.065 | 0.145 / 0.104 | 0.049 / 0.062 | 0.205 / 0.083 |
| P95 slip L/R (m/s) | 0.080 / 0.131 | 0.113 / 0.100 | 0.094 / 0.139 | 0.104 / 0.118 |
| Max slip L/R (m/s) | 2.901 / 0.379 | 1.332 / 1.119 | 0.168 / 0.281 | 3.126 / 0.793 |
| Self-collision frames | 10.81% | 1.00% | 0.00% | 7.11% |
| Max self-collision depth (mm) | 26.96 | 20.42 | 0.00 | 24.40 |
| Non-foot floor frames | 0 | 0 | 0 | 0 |
| Joint limit violation frames | 0 | 0 | 0 | 0 |
| Velocity violation segments | 0 | 0 | 0 | 0 |
| Max joint segment speed (rad/s) | 18.893 | 8.145 | 10.764 | 8.772 |

Values reproduced from the final comparison report. L/R = left/right; candidate support is an interval-level geometric label, not a force measurement. Native touching is collision-detector-based, not a loaded-contact measurement. Percentages are rounded independently. Self-collision counts use the configured depth threshold and model collision filters. Slip RMS and percentiles are conditional on candidate support probes; the sliding fraction uses foot-level intervals.

## Interpretation and initial M3 candidate

All four clips satisfy the checked joint position and configured joint velocity limits, yet contact proxies and self-collision rates vary substantially. This illustrates why FK agreement and actuator-range checks alone do not certify motion quality.

`g1_walk1_subject2` is the provisional first tracking candidate: 84.2% candidate support coverage, the lowest maximum joint speed (8.145 rad/s), 10/999 frames with detected significant self-collision, and maximum foot penetration of 1.77 mm. However, it is slow (0.167 m/s), has very little native touching, and contains nonzero slip and wrist–hip collisions. The last reported collision peaks are near 19.9 s. Inspect the video and per-frame arrays before choosing a contiguous stepping segment. Do not assume all collisions are at the end, or choose a stationary segment simply to improve scores.

`g1_walk1_subject5` is collision-free under the native filters and threshold, but only 16.4% of intervals have candidate support. Its low conditional RMS slip is based on a small support subset and is not evidence of better overall contact quality. Walk1 S1 and Walk2 S1 show more significant self-collision and greater peak slip. Path length greatly exceeds net displacement in all four clips; mean horizontal speed measures motion along the path, not sustained forward velocity.

### Sensitivity check (exploratory)

In a separate local MuJoCo 3.17.0 audit of Walk1 S1, increasing the candidate height from 20 to 30 mm increased near-ground frame fractions from 32.3% / 23.2% to 71.6% / 77.6%, and RMS slip from 0.134 / 0.065 to 0.347 / 0.223 m/s. Native touching remained zero. This changes the diagnostic sample selection, not the reference itself. This exploratory comparison is not pooled with the MuJoCo 3.13.0 benchmark.

## Limitations and next stage

The diagnostics do not measure actual contact forces, infer exact stance labels, guarantee collision absence across untested geometry pairs, or solve constrained inverse dynamics. Thresholds are heuristic. No automatic trajectory repair is performed. Four clips from one dataset do not establish generalization, and the results are not hardware safety evidence.

The core M2 pipeline is implemented and benchmarked. The next experiment is single-reference, physics-based tracking in Isaac Lab with reference state initialization, tracking rewards and force-based simulated contact diagnostics. Confirm the selected clip or segment before training; build the GPU-vectorized motion library during M3 as multi-motion training becomes necessary. Large-scale dataset ingestion is deferred to M5.

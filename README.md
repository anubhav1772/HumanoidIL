<h1 align="center">HumanoidIL</h1>

<p align="center">
  <strong>Humanoid robot learning from expert policies and human motion — imitation learning, retargeting and physics-based whole-body control.</strong>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="Isaac Lab 3.0" src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?logo=nvidia&amp;logoColor=white">
  <img alt="MuJoCo" src="https://img.shields.io/badge/Visualization-MuJoCo-202D40">
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree%20G1-467B66">
  <img alt="Multi-skill tracking" src="https://img.shields.io/badge/Multi--skill%20tracking-98.05%25-22863A">
</p>

<p align="center">
  <img src="media/g1_multiskill_running.gif" alt="Unitree G1 reference-conditioned running: retargeted reference and physics-based rollout" width="100%">
  <br><sub>Running — GMR-retargeted reference (left), physics-based G1 rollout (right). Deterministic refinement rollout in Isaac Lab / PhysX, rendered in MuJoCo.</sub>
</p>

HumanoidIL is a modular robot learning framework for the 29-DoF Unitree G1, combining expert-policy imitation, human motion retargeting and reference-conditioned reinforcement learning in Isaac Lab.

[Motion tracking](#multi-skill-whole-body-motion-tracking) · [Teleoperation](#webcam-based-human-teleoperation) · [BC and DAgger](#expert-policy-imitation) · [Pretrained policies](#pretrained-policies) · [Training and evaluation](#quick-start-multi-skill-tracking) · [Roadmap](#development-roadmap)

## Multi-skill whole-body motion tracking

<table>
  <tr>
    <th>Aiming</th>
    <th>Dancing</th>
  </tr>
  <tr>
    <td width="50%"><img src="media/g1_multiskill_aiming.gif" alt="Aiming reference and physically tracked G1 motion" width="100%"></td>
    <td width="50%"><img src="media/g1_multiskill_dancing.gif" alt="Dancing reference and physically tracked G1 motion" width="100%"></td>
  </tr>
</table>

Representative deterministic rollouts from multi-skill refinement. The same policy tracks walking, running, aiming and dancing without a separate skill-specific network or explicit skill label. See also the [single-motion walking demonstration](#single-motion-tracking-baseline).

### Method

```mermaid
flowchart LR
    H[Human BVH] --> G[GMR retargeting]
    G --> A[Motion audit and crop selection]
    A --> L[GPU motion library]
    L --> S[Motion sampling and RSI]
    S --> E[Parallel G1 environments]
    E --> O[Reference-conditioned observations]
    O --> P[Residual PPO actor]
    P --> C[Joint targets and PD control]
    C --> E
    E --> U[PPO updates]
    U --> P
    E --> S
```

The actor maps 214-dimensional robot/reference observations to 29 residual joint actions. PD control tracks the next reference joint positions plus bounded residual corrections, at a 50 Hz policy rate and 200 Hz physics rate.

Training uses 2,048 parallel environments, a GPU-resident reference library, independent reference-state initialization (RSI), adaptive motion sampling based on episode duration and bounded Gaussian exploration. Periodic deterministic rollouts use a separate evaluation robot. The selected multi-skill policy lineage uses 196.6M training transitions, excluding walking pretraining and the separate uniform refinement run.

See [multi-motion training](docs/MULTI_MOTION_TRAINING.md) and [tracking refinement](docs/TRACKING_REFINEMENT.md) for the architecture, sampling formulation and PPO configuration.

### Completion benchmark

Eight curated references cover four skill categories. Each policy is evaluated on 32 deterministic four-second windows per reference (200 steps, seed 42).

| Skill / reference | Walking transfer | Multi-skill PPO-2000 | Adaptive-500 | Adaptive-1500 | Adaptive-2000 |
|---|---:|---:|---:|---:|---:|
| Walking — `walk1_subject2` | 32/32 | 32/32 | 32/32 | 32/32 | **32/32** |
| Walking — `walk2_subject1` | 31/32 | 32/32 | 32/32 | 32/32 | **32/32** |
| Running — `run1_subject5` | 17/32 | 21/32 | 23/32 | 24/32 | **27/32** |
| Running — `run2_subject4` | 0/32 | 0/32 | 16/32 | 32/32 | **32/32** |
| Aiming — `aiming1_subject4` | 0/32 | 29/32 | 29/32 | 32/32 | **32/32** |
| Aiming — `aiming2_subject5` | 0/32 | 20/32 | 32/32 | 32/32 | **32/32** |
| Dancing — `dance2_subject2` | 15/32 | 32/32 | 32/32 | 31/32 | **32/32** |
| Dancing — `dance1_subject2` | 32/32 | 32/32 | 32/32 | 32/32 | **32/32** |
| **Overall** | 127/256 | 198/256 | 228/256 | 247/256 | **251/256** |
| **Completion rate** | 49.61% | 77.34% | 89.06% | 96.48% | **98.05%** |

At the matched 500-iteration refinement budget, uniform sampling achieves 87.89% completion and adaptive sampling 89.06%. The comparison uses one training seed; subsequent refinement continues only the adaptive branch.

### Tracking fidelity and smoothness

| Metric | PPO-2000 | Adaptive-500 | Adaptive-1500 | Adaptive-2000 |
|---|---:|---:|---:|---:|
| Joint position error (rad) ↓ | 0.1377 | 0.1261 | 0.1068 | **0.0980** |
| Joint velocity error (rad/s) ↓ | 2.1887 | 1.7363 | 1.2442 | **1.1297** |
| Root position error (cm) ↓ | 16.16 | 10.61 | 8.77 | **7.72** |
| Residual action acceleration (s⁻²) ↓ | — | 1,896.82 | 837.96 | **724.20** |
| Joint acceleration error (rad/s²) ↓ | — | 99.50 | 57.89 | **51.53** |

Continued refinement reduces residual action acceleration by 61.8% and joint acceleration tracking error by 48.2% relative to Adaptive-500, without adding smoothness rewards.

See [multi-skill data pipeline](docs/MULTISKILL.md) and [checkpoint resumption and smoothness](docs/REFINEMENT_RESUME_SMOOTHNESS.md) for diagnostics and metric definitions.

### Zero-shot generalization and continuous tracking

Adaptive-2000 is evaluated without fine-tuning on four unseen reference sequences and on longer, continuous motion segments.

| Evaluation | References | Horizon | Completed episodes | Completion rate | Root position error (cm) ↓ |
|---|---:|---:|---:|---:|---:|
| Training references | 8 | 4 s | 251/256 | 98.05% | 7.72 |
| Held-out references | 4 | 4 s | 117/128 | 91.41% | 16.40 |
| Training subset | 3 | 10 s | 96/96 | 100% | 8.14 |
| Held-out references | 4 | 10 s | 91/128 | 71.09% | 19.65 |

Evaluation uses source-disjoint held-out sequences, reference-state initialization and 32 deterministic rollouts per reference (seed 42). The 10-second tests use longer reference windows and a different remaining-time observation schedule; the training subset excludes clips that are too short.

**Current limitations:** Joint oscillations, foot sliding and global trajectory drift remain. On the unseen walking reference, only 1/32 ten-second episodes completes; the other 31 terminate on root-position error rather than root height or orientation. Tracking errors are averaged over observed transitions, so episode duration affects the comparison. Hardware deployment and live teleoperation remain unvalidated.

See [generalization evaluation](docs/GENERALIZATION_EVALUATION.md) for the held-out and extended-horizon protocols, and [evaluation recording](docs/EVALUATION_RECORDING.md) for physical rollout recording and visualization.

## Human motion retargeting

<p align="center">
  <img src="media/g1_walk_comparison.gif" alt="Synchronized human motion-capture skeleton and retargeted Unitree G1 mesh in MuJoCo" width="100%">
  <br><sub>Human motion capture (left) and GMR-retargeted Unitree G1 (right), synchronized in reference time.</sub>
</p>

The motion pipeline converts LAFAN1 BVH sequences into named 29-joint G1 reference trajectories using [General Motion Retargeting (GMR)](https://github.com/YanjieZe/GMR). It preserves root pose, joint positions, estimated velocities and source-motion provenance for reference-conditioned RL.

```mermaid
flowchart LR
    H[Human BVH] --> F[Skeleton preprocessing]
    F --> G[GMR differential IK]
    G --> R[50 Hz G1 reference]
    R --> A[Trajectory audit]
    R --> I[Isaac Lab FK validation]
    R --> M[MuJoCo mesh playback]
    H --> C[Synchronized comparison]
    M --> C
    A --> T[Reference-conditioned RL]
```

The retargeted robot poses were verified against Isaac Lab and MuJoCo forward kinematics. Geometric contact, slip, collision and joint-limit audits help select reference intervals before physical training; these checks do not establish dynamic feasibility.

See [retargeting](docs/MOTION_RETARGETING.md), [FK validation](docs/MOTION_PLAYBACK.md), [MuJoCo playback](docs/MUJOCO_PLAYBACK.md), [motion quality](docs/MOTION_QUALITY.md) and [quality benchmark](docs/MOTION_QUALITY_RESULTS.md).

## Single-motion tracking baseline

<p align="center">
  <img src="media/g1_motion_tracking.gif" alt="Retargeted G1 reference and physics-controlled G1 after 2000 PPO iterations" width="100%">
  <br><sub>Reference motion (left) and PPO-controlled G1 (right), after 2,000 training iterations. PhysX rollout rendered in MuJoCo.</sub>
</p>

Before multi-skill training, residual PPO was validated on a single walking reference (`walk1_subject2`).

| Metric | Reference-PD | PPO-500 | PPO-2000 |
|---|---:|---:|---:|
| Completed episodes ↑ | 0/64 | 50/64 | **64/64** |
| Completion rate ↑ | 0% | 78.13% | **100%** |
| Mean episode length (steps) ↑ | 50.02 | 189.38 | **200.00** |
| Root-position error (cm) ↓ | 19.37 | 25.13 | **8.03** |
| Root-orientation error (°) ↓ | 16.88 | 13.23 | **4.37** |
| Local body-position error (cm) ↓ | 4.88 | 5.49 | **3.23** |
| Mean step reward ↑ | 4.456 | 4.539 | **5.321** |

Evaluation: 64 deterministic four-second episodes per controller, seed 42. This is a single-reference baseline, separate from the multi-skill benchmark above.

See [motion tracking](docs/MOTION_TRACKING.md) and [periodic video evaluation](docs/PERIODIC_TRACKING_VIDEO.md).

## Expert-policy imitation

<p align="center">
  <img src="media/expert_vs_bc_vs_dagger.gif" alt="Three-way comparison of PPO expert, BC-Full and DAgger-3 in Isaac Lab" width="100%">
  <br><sub>PPO expert (left), BC-Full (centre), DAgger-3 (right). Qualitative forward-locomotion comparison.</sub>
</p>

```mermaid
flowchart LR
    E[RL expert] --> C[Parallel demonstrations]
    C --> D[Audit and preprocess]
    D --> B[Behaviour cloning]
    B --> S[Student policy]
    S --> R[Student rollouts]
    E --> L[Expert labels on student observations]
    R --> L
    L --> A[Aggregate datasets]
    D --> A
    A --> T[Supervised fine-tuning]
    T --> S
    S --> V[Closed-loop evaluation]
    S -. Planned .-> P[Portable deployment]
```

A frozen PPO expert provides demonstrations for supervised learning. DAgger then collects expert labels on student-induced observations and fine-tunes the student on the aggregated dataset.

### Behaviour cloning

<p align="center">
  <img src="media/expert_vs_bc_e2_long.gif" alt="PPO expert and E2-long BC student" width="100%">
  <br><sub>Expert vs E2-long BC student; clean forward locomotion with sampled whole-body commands.</sub>
</p>

The BC student maps 1,060 observation features (10 frames × 106) to 29 joint actions using an ELU MLP (1060 → 512 → 256 → 128 → 29) with a frozen observation normalizer. The dataset contains 4.864M raw expert transitions.

Across the ten-scenario benchmark, BC-Full achieves **99.69% of the expert's mean step reward**, with no premature terminations in 2,560 completed episodes (seed 2028).

See [BC implementation](docs/BC.md), [BC results](docs/BC_RESULTS.md) and [closed-loop evaluation](docs/CLOSED_LOOP.md).

### Interactive imitation learning (DAgger)

DAgger collects 1.536M additional expert labels over three rounds. Continued BC-3 uses the same additional optimization budget (7,500 updates) without the new labels.

Evaluation uses three independent seeds (2029–2031), sampled commands and default randomization, with 768,000 transitions per policy.

| Metric | BC-Full | Continued BC-3 | DAgger-3 |
|---|---:|---:|---:|
| Online imitation MSE ↓ | 0.006895 ± 0.000122 | 0.005653 ± 0.000111 | **0.004934 ± 0.000030** |
| Mean P99.9 transition MSE ↓ | 0.121531 | 0.096159 | **0.081188** |
| Maximum transition MSE ↓ | 13.402944 | 15.414317 | **0.516603** |
| Premature terminations | 2 | 2 | 2 |
| Mean step reward ↑ | 0.073401 | 0.073634 | **0.073770** |

DAgger-3 reduces online imitation MSE by **28.4%** relative to BC-Full and **12.7%** relative to continued BC. The premature termination count is unchanged. MSE is reported as mean ± sample standard deviation across evaluation seeds.

See [DAgger implementation](docs/DAGGER.md) and [DAgger results](docs/DAGGER_RESULTS.md).

## Pretrained policies

| Policy | Checkpoint | Format |
|---|---|---|
| PPO expert | [`policy.pt`](checkpoints/g1/expert/policy.pt) | TorchScript |
| BC-Full | [`bc_full.pt`](checkpoints/g1/student/bc_full.pt) | PyTorch |
| DAgger-3 | [`dagger_03.pt`](checkpoints/g1/student/dagger_03.pt) | PyTorch |
| Single-motion PPO-2000 | [`ppo_single_motion.pt`](checkpoints/g1/tracking/ppo_single_motion.pt) | RSL-RL / PyTorch |
| Multi-skill PPO-2000 | [`model_1999.pt`](checkpoints/g1/tracking/multiskill_2000/model_1999.pt) | RSL-RL / PyTorch |
| Adaptive-500 | [`model_499.pt`](checkpoints/g1/tracking/adaptive_500/model_499.pt) | RSL-RL / PyTorch |
| Adaptive-1500 | [`model_1499.pt`](checkpoints/g1/tracking/adaptive_1500/model_1499.pt) | RSL-RL / PyTorch |
| **Adaptive-2000 (recommended)** | [`model_1999.pt`](checkpoints/g1/tracking/adaptive_2000/model_1999.pt) | RSL-RL / PyTorch |

The student checkpoints contain the frozen normalizer, architecture and runtime contract; no demonstration data are needed for simulation playback. See the [student model card](checkpoints/g1/student/README.md).

The multi-skill checkpoints require the 29-DoF reference library and matching training `contract.json` and `config.json` stored beside the weights. They are not standalone velocity-command locomotion policies. Adaptive-1500/2000 also contain embedded refinement learning state; legacy Adaptive-500 requires its original `run.json` and `sampling_final.json` for migration. Use trusted checkpoints only. Reference arrays are generated locally rather than bundled with the repository.

## Quick start: multi-skill tracking

### 1. Prepare the motion library

Use the GMR host environment for retargeting and audit, then the configured Isaac Lab Docker environment for physical training. The eight-clip training manifest is `datasets/motion/multiskill_v1/curated_221/library_train.json`. See [motion retargeting](#quick-start-human-motion-retargeting) and [multi-motion setup](docs/MULTI_MOTION_TRAINING.md) to generate the initial two-walking-motion seed library, `datasets/motion/library_curated.json`.

<details>
<summary><strong>Batch retargeting, curation and validation</strong></summary>

On the host, after preparing the walking seed library and obtaining LAFAN1 locally:

```bash
source ../GMR/.venv/bin/activate
BATCH=datasets/motion/multiskill_v1

python -m humanoid_il.scripts.motion.batch_retarget plan \
    --raw-root datasets/motion/raw/lafan1 \
    --seed-manifest datasets/motion/library_curated.json \
    --batch-root "$BATCH" --gmr ../GMR --max-source-frames 600 --seed 42

python -u -m humanoid_il.scripts.motion.batch_retarget process \
    --plan "$BATCH/plan.json" --plot

python -m humanoid_il.scripts.motion.batch_retarget curate \
    --plan "$BATCH/plan.json" --output "$BATCH/curated_221" \
    --episode-steps 200 --min-frames 221 --clips-per-skill 2 --heldout-per-skill 1

python -m humanoid_il.scripts.motion.batch_retarget preview \
    --review "$BATCH/curated_221/review.json" --split train \
    --output "$BATCH/previews_train"
```

The benchmark used the following half-open reference-frame crops in this order. Source categories are filename labels, and selected intervals were visually reviewed after geometric audits.

| Reference | Frame interval | States |
|---|---|---:|
| `walk1_subject2` | [0, 950) | 950 |
| `walk2_subject1` | [101, 510) | 409 |
| `run1_subject5` | [0, 406) | 406 |
| `run2_subject4` | [578, 847) | 269 |
| `aiming1_subject4` | [127, 991) | 864 |
| `aiming2_subject5` | [755, 999) | 244 |
| `dance2_subject2` | [0, 800) | 800 |
| `dance1_subject2` | [0, 285) | 285 |

Keep generated reference arrays private. Exact checkpoint evaluation and resume require a matching motion-library contract. If regenerated references have different hashes, use `--transfer-eval` for a compatible library and report it separately. The initial held-out library lacked an eligible walking reference; the supplemental curation workflow resolves this in the [generalization evaluation](docs/GENERALIZATION_EVALUATION.md).

Inside Isaac Lab Docker, use the configured Python wrapper from the repo root (or the equivalent Isaac Lab launcher on another installation):

```bash
TRAIN=datasets/motion/multiskill_v1/curated_221/library_train.json

python -m humanoid_il.scripts.motion.inspect_motion_library \
    --manifest "$TRAIN" --episode-steps 200 --sample-count 2048 \
    --device cuda:0 --output outputs/motion/library_inspection.json

python -u -m humanoid_il.scripts.motion.smoke_multi_tracking \
    --manifest "$TRAIN" --num-envs 64 --episode-steps 200 --steps 220 \
    --seed 42 --output outputs/motion/multiskill_smoke --visualizer none
```

Review the generated library and physical RSI checks before training. Use fresh output directories. See [multi-skill instructions](docs/MULTISKILL.md) for audit criteria and provenance.

</details>

### 2. Evaluate the final trained policy

Inside Isaac Lab Docker, from the repository root:

```bash
TRAIN=datasets/motion/multiskill_v1/curated_221/library_train.json
FINAL_CKPT=checkpoints/g1/tracking/adaptive_2000/model_1999.pt

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest "$TRAIN" --checkpoint "$FINAL_CKPT" \
    --episodes-per-motion 32 --episode-steps 200 --seed 42 \
    --smoothness-diagnostics --output outputs/motion/adaptive2000_eval \
    --visualizer none
```

The evaluator uses deterministic policy actions and writes overall, per-motion and per-episode results, including smoothness diagnostics. Change the checkpoint and output directory to compare policies. Use `--mode pd` without `--checkpoint` for the reference-PD baseline.

### 3. Train a multi-skill policy

<details>
<summary><strong>Baseline PPO training and refinement</strong></summary>

Train from the validated two-walking-motion checkpoint, preserving its adjacent configuration and contract. Set the actual local path to that run (see [multi-motion training](docs/MULTI_MOTION_TRAINING.md)). The trainer also supports training from scratch by omitting `--warm-start`; that is not the initialization used for the reported benchmark.

```bash
TRAIN=datasets/motion/multiskill_v1/curated_221/library_train.json
read -r -p 'Path to two-walking-motion checkpoint: ' WALK_CKPT
test -f "$WALK_CKPT" || exit 1

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --num-envs 2048 --iterations 2000 \
    --seed 42 --warm-start "$WALK_CKPT" --video-interval 100 \
    --logger wandb --wandb-project HumanoidIL-MultiSkillTracking \
    --run-name multiskill_baseline --output outputs/motion/multiskill_ppo \
    --visualizer none
```

The original baseline used two 1,000-iteration stages; this command requests the same total budget in one run. Checkpoint numbering starts at zero.

Start a new adaptive refinement experiment using the baseline checkpoint and its metadata (fresh Adam state and reset noise):

```bash
BASE_CKPT=checkpoints/g1/tracking/multiskill_2000/model_1999.pt
# Alternatively set BASE_CKPT to your newly trained model_1999.pt.

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --num-envs 2048 --iterations 500 \
    --seed 42 --warm-start "$BASE_CKPT" --refine-exploration \
    --adaptive-sampling --smoothness-diagnostics --video-interval 50 \
    --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name refine_adaptive --output outputs/motion/refinement_ppo \
    --visualizer none
```

Omit `--adaptive-sampling` for uniform refinement. Use `--logger tensorboard` if W&B is not configured. Periodic videos need the matching GMR model and meshes; disable them with `--video-interval 0`.

</details>

### 4. Resume refined training

To resume a current refinement checkpoint, retain its original learning configuration, seed and environment count. `--iterations` specifies *additional* iterations, not the target iteration number.

```bash
TRAIN=datasets/motion/multiskill_v1/curated_221/library_train.json
RESUME_CKPT=checkpoints/g1/tracking/adaptive_1500/model_1499.pt

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --num-envs 2048 --iterations 500 \
    --seed 42 --resume "$RESUME_CKPT" --refine-exploration \
    --adaptive-sampling --smoothness-diagnostics --video-interval 50 \
    --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name adaptive_resume500 --output outputs/motion/refinement_ppo \
    --visualizer none
```

Resume restores the optimizer, learning rate, learned exploration noise and sampler state. Simulator trajectories restart. For the historical Adaptive-500 checkpoint, see [legacy migration](docs/REFINEMENT_RESUME_SMOOTHNESS.md).

Periodic recording and logging are documented in [video evaluation](docs/PERIODIC_TRACKING_VIDEO.md) and [tracking refinement](docs/TRACKING_REFINEMENT.md).

## Quick start: expert-policy imitation

Run from the repository root using a configured Isaac Lab 3.0 environment. On the tested Docker setup, activate the virtual environment before invoking the Isaac Lab launcher. Adjust the installation paths for other systems.

```bash
source /opt/isaaclab-venv/bin/activate
ISAACLAB_ROOT=/workspace/isaaclab
```

### Run the DAgger student

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p -m humanoid_il.scripts.bc.play_bc \
    --checkpoint checkpoints/g1/student/dagger_03.pt \
    --output outputs/closed_loop/dagger_03_demo \
    --num_envs 128 --steps 2000 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 --visualizer none
```

To run BC-Full instead, use `checkpoints/g1/student/bc_full.pt` and a fresh output directory. For online expert disagreement, add `--expert-disagreement`. For original sampled commands and default randomization, omit both `--velocity` and `--clean`. Use a fresh output directory for each run.

### Run the original expert

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p -m humanoid_il.scripts.bc.play_bc \
    --policy expert --checkpoint checkpoints/g1/expert/policy.pt \
    --output outputs/closed_loop/expert_demo \
    --num_envs 128 --steps 2000 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 --visualizer none
```

For native video recording, use `--num_envs 1 --steps 1005 --record-video --video-steps 1000 --video-stride 2` and omit `--visualizer none`. The comparison utility also produces labeled side-by-side MP4/GIF, local HTML reports and optional W&B logging; see [comparison documentation](docs/COMPARISON.md).

## Webcam-based human teleoperation

<p align="center">
  <img src="media/teleoperation/g1_teleop_dynamic.gif" alt="Webcam-based human motion reconstruction and GMR-retargeted Unitree G1" width="100%">
  <br><sub>Dynamic human motion — reconstructed human skeleton (left) and GMR-retargeted Unitree G1 (right), synchronized in source time.</sub>
</p>

<table>
  <tr>
    <th>Standing pose</th>
    <th>T-pose</th>
  </tr>
  <tr>
    <td width="50%"><img src="media/teleoperation/g1_teleop_standing.gif" alt="Standing pose reconstruction and G1 retargeting" width="100%"></td>
    <td width="50%"><img src="media/teleoperation/g1_teleop_tpose.gif" alt="T-pose reconstruction and G1 retargeting" width="100%"></td>
  </tr>
</table>

A low-cost, markerless human motion acquisition and retargeting pipeline using a single Logitech RGB webcam, MediaPipe Pose Landmarker (Full) and General Motion Retargeting (GMR). Human movements are reconstructed as calibrated 3D skeletal trajectories and mapped to the 29-DoF Unitree G1 through differential inverse kinematics.

### Method

```mermaid
flowchart LR
    C[Logitech webcam] --> P[MediaPipe pose estimation]
    P --> O[Operator calibration]
    O --> S[Fixed-length skeleton]
    S --> F[Temporal filtering]
    F --> H[Hierarchical occlusion recovery]
    H --> G[GMR differential IK]
    G --> R[G1 joint references]
    R --> M[MuJoCo playback]
    R -. Planned .-> W[Physics-based whole-body tracking]
```

The pipeline includes:

- Operator-specific calibration using standing and T-pose recordings.
- Fixed-length skeletal reconstruction and segment orientation estimation.
- Timestamp-aware causal temporal filtering.
- Parent-relative arm recovery and angular rate-limited reacquisition.
- Position-dominant GMR inverse kinematics adapted to MediaPipe skeletons.
- Valid motion interval selection and synchronized human–robot visualization.

### Initial evaluation

All experiments were performed locally using a single Logitech webcam, without dedicated motion-capture equipment or GPU-based pose estimation.

| Metric | Result |
|---|---:|
| Pose acquisition rate | ~15 Hz |
| Standing and T-pose segment validity | 100% |
| Dynamic frames with all segments measured | 59.78% |
| Dynamic frame availability after temporal filtering | 61.11% |
| Dynamic frame availability after hierarchical recovery | 64.44% |
| Right upper-arm P95 angular speed reduction after recovery | 51.3% |
| Retargeted dynamic motion | 290 frames across 3 clips |
| Maximum reconstructed bone-length error | ~0 mm |
| Robot joint-limit violation frames | 0 |

**Current limitations:** Monocular pose estimation remains sensitive to self-occlusion and depth ambiguity. Absolute root translation and anatomical limb twist are not fully observable. Missing motion intervals are excluded from offline retargeting. Knee-position errors and occasional joint velocity peaks remain. The current results demonstrate offline kinematic retargeting; live teleoperation, physical balance and contact-consistent whole-body tracking remain under development.

See [pose estimation](docs/TELEOPERATION_POSE.md), [operator calibration](docs/TELEOPERATION_CALIBRATION.md), [skeleton reconstruction](docs/TELEOPERATION_SKELETON.md), [temporal filtering](docs/TELEOPERATION_FILTERING.md), [occlusion recovery](docs/TELEOPERATION_ARM_RECOVERY.md) and [GMR integration](docs/TELEOPERATION_GMR.md).

## Quick start: human motion retargeting

Retarget on a Linux host (e.g. GCP, outside Isaac Lab Docker), then inspect the generated references in MuJoCo on a local desktop. Keep GMR and Isaac Lab in separate Python environments.

<details>
<summary><strong>1. Install GMR and generate G1 references on GCP</strong></summary>

Install Git, unzip and [uv](https://docs.astral.sh/uv/getting-started/installation/) if not already available. For reproducibility, use the GMR revision below rather than its moving main branch.

```bash
mkdir -p ~/workspace
cd ~/workspace
git clone https://github.com/YanjieZe/GMR.git
cd GMR
git checkout 25f56db79ac411258b377b6d4ccba0c8ff3372ac
uv sync
uv pip install --python .venv/bin/python daqp matplotlib pillow
source .venv/bin/activate
```

If HumanoidIL is not already cloned, clone it alongside GMR:

```bash
cd ~/workspace
git clone https://github.com/anubhav1772/HumanoidIL.git
cd HumanoidIL
```

If it is already present, simply run `cd ~/workspace/HumanoidIL`. Do not install HumanoidIL's Isaac Lab dependencies into the GMR environment.

Download `lafan1/lafan1.zip` from the [official LAFAN1 repository](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) and extract it locally:

```bash
mkdir -p datasets/motion/raw/lafan1
unzip /path/to/lafan1.zip -d datasets/motion/raw/lafan1
BVH=$(find datasets/motion/raw/lafan1 -iname 'walk*.bvh' | sort | head -n 1)
test -f "$BVH" || { echo 'No walking BVH found'; exit 1; }

python -m humanoid_il.scripts.motion.retarget_bvh \
    --bvh "$BVH" --max-frames 600 \
    --gmr-revision "$(git -C ../GMR rev-parse HEAD)" \
    --output datasets/motion/retargeted/g1_walk_20s
```

600 source frames are approximately 20 seconds at 30 Hz. Omit `--max-frames` for the entire sequence; choose a fresh output directory for each run. No SMPL assets or Isaac Sim installation are needed for this BVH workflow. The output contains `reference.npz`, `skeletons.npz`, `metadata.json` and `audit.json`.

</details>

<details>
<summary><strong>2. Transfer and visualize locally in MuJoCo</strong></summary>

On your laptop, use a separate Python environment with NumPy, SciPy and MuJoCo. Only the GMR MJCF and its meshes are required locally; the full GMR dependency stack is not needed for playback.

```bash
mkdir -p ~/Github
cd ~/Github
git clone https://github.com/YanjieZe/GMR.git
git -C GMR checkout 25f56db79ac411258b377b6d4ccba0c8ff3372ac
test -d HumanoidIL || git clone https://github.com/anubhav1772/HumanoidIL.git
cd HumanoidIL
python -m pip install numpy scipy mujoco matplotlib pillow 'imageio[ffmpeg]'
mkdir -p datasets/motion/retargeted
```

Transfer the generated reference bundle privately (replace the placeholders with your own GCP instance, username and zone):

```bash
gcloud compute scp --recurse \
    USER@INSTANCE:~/workspace/HumanoidIL/datasets/motion/retargeted/g1_walk_20s \
    datasets/motion/retargeted/ --zone=ZONE
```

Interactive viewer (loops by default; press the viewer close button to stop):

```bash
python -m humanoid_il.scripts.motion.play_mujoco \
    --motion datasets/motion/retargeted/g1_walk_20s \
    --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml
```

Add `--check-only` for FK verification without a viewer, `--speed 0.5` for slow motion, or `--record-video outputs/motion/g1_walk_20s.mp4` for offline recording.

</details>

<details>
<summary><strong>3. Record a synchronized human/G1 comparison</strong></summary>

```bash
python -m humanoid_il.scripts.motion.record_comparison \
    --motion datasets/motion/retargeted/g1_walk_20s \
    --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
    --output outputs/motion/g1_walk_comparison.mp4 \
    --label 'Walking | LAFAN1'
```

With FFmpeg installed, convert to a GIF:

```bash
ffmpeg -i outputs/motion/g1_walk_comparison.mp4 \
    -vf "fps=20,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" \
    -loop 0 outputs/motion/g1_walk_comparison.gif
```

Both panels use the same reference timestamp, with human joint positions interpolated from the source rate. Cameras follow the pelvis separately; image scales are not calibrated. Keep generated data and recordings local unless redistribution is permitted.

</details>

See the [full setup and reference schema](docs/MOTION_RETARGETING.md) for installation details and [Isaac Lab validation](docs/MOTION_PLAYBACK.md) for the optional numerical cross-simulator check.

## Data and documentation

Expert demonstrations, memory-mapped training arrays and human-motion references are generated locally and excluded from Git.

| Topic | Documentation |
|---|---|
| Expert data and imitation | [Dataset metadata](docs/datasets/g1_expert_v1/), [BC](docs/BC.md), [DAgger](docs/DAGGER.md), [closed-loop evaluation](docs/CLOSED_LOOP.md) |
| Human motion | [Retargeting](docs/MOTION_RETARGETING.md), [FK validation](docs/MOTION_PLAYBACK.md), [quality audits](docs/MOTION_QUALITY.md), [comparison recording](docs/MOTION_COMPARISON.md) |
| Reference-conditioned RL | [Single-motion tracking](docs/MOTION_TRACKING.md), [multi-motion training](docs/MULTI_MOTION_TRAINING.md), [multi-skill pipeline](docs/MULTISKILL.md) |
| Refinement and diagnostics | [Adaptive sampling](docs/TRACKING_REFINEMENT.md), [resume and smoothness](docs/REFINEMENT_RESUME_SMOOTHNESS.md), [video](docs/PERIODIC_TRACKING_VIDEO.md), [logging](docs/TRACKING_LOGGING.md) |
| Generalization and evaluation recording | [Held-out and continuous tracking](docs/GENERALIZATION_EVALUATION.md), [rollout recording](docs/EVALUATION_RECORDING.md) |

## Development roadmap

- [x] **M1 — Expert-policy imitation:** behaviour cloning, DAgger and closed-loop evaluation.
- [x] **M2 — Human motion retargeting:** GMR, trajectory auditing and cross-simulator validation.
- [x] **M3 — Whole-body motion tracking**
  - [x] Single-motion and multi-skill residual PPO
  - [x] GPU motion library, independent RSI and adaptive sampling
  - [x] Bounded exploration, checkpoint resumption and smoothness diagnostics
  - [x] Held-out reference evaluation and longer-horizon tracking
  - [x] Evaluation rollout recording and failure diagnostics
- [ ] **M4 — Human teleoperation:** pose estimation, interactive retargeting and demonstration recording.
- [ ] **M5 — Scalable demonstration datasets:** multi-source ingestion, augmentation and export.
- [ ] **M6 — Advanced imitation learning:** temporal policies, diffusion, flow matching and RL fine-tuning.
- [ ] **Portable deployment:** policy export, runtime integration and hardware validation.

## Tested environment

| Component | Configuration |
|---|---|
| Python | 3.12.14 |
| PyTorch / CUDA runtime | 2.11.0+cu130 / 13.0 |
| Isaac Lab / physics | 3.0 / PhysX |
| Warp | 1.17.0 |
| NVIDIA driver | 595.112.07 |
| GPU / platform | NVIDIA L4 / Google Cloud Platform |
| Execution | Docker |
| Experiment tracking | W&B (optional) |

Retargeting runs in a separate GMR environment (Python 3.13). MuJoCo is used for visualization and FK checks; physical policy evaluation currently uses Isaac Lab.

## Acknowledgements and citations

Human motion retargeting uses [General Motion Retargeting (GMR)](https://github.com/YanjieZe/GMR), distributed under the MIT licence. Human motion-capture sequences are sourced from the [Ubisoft La Forge Animation Dataset (LAFAN1)](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The original dataset and generated reference arrays are not distributed with this repository. Motion demonstrations are intended for non-commercial research and education; redistribution of adapted data, media or trained checkpoints must be assessed under the source licence and applicable permissions.

- Araujo et al., [Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking](https://arxiv.org/abs/2510.02252), 2025.
- Harvey et al., *Robust Motion In-Betweening*, ACM Transactions on Graphics (SIGGRAPH), 2020.

<details>
<summary>BibTeX</summary>

```bibtex
@article{joao2025gmr,
  title={Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking},
  author={Joao Pedro Araujo and Yanjie Ze and Pei Xu and Jiajun Wu and C. Karen Liu},
  year={2025},
  journal={arXiv preprint arXiv:2510.02252}
}

@software{ze2025gmr,
  title={GMR: General Motion Retargeting},
  author={Yanjie Ze and João Pedro Araújo and Jiajun Wu and C. Karen Liu},
  year={2025},
  url={https://github.com/YanjieZe/GMR},
  note={GitHub repository}
}

@article{harvey2020robust,
  author={Félix G. Harvey and Mike Yurick and Derek Nowrouzezahrai and Christopher Pal},
  title={Robust Motion In-Betweening},
  journal={ACM Transactions on Graphics (Proceedings of ACM SIGGRAPH)},
  publisher={ACM},
  volume={39},
  number={4},
  year={2020}
}
```

</details>

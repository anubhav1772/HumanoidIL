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
  <img alt="4.864M demonstrations" src="https://img.shields.io/badge/Demonstrations-4.864M-0078D4">
  <img alt="Behaviour cloning" src="https://img.shields.io/badge/BC-Validated-22863A">
  <img alt="DAgger" src="https://img.shields.io/badge/DAgger-Validated-22863A">
  <img alt="Motion retargeting" src="https://img.shields.io/badge/Motion%20Retargeting-GMR-22863A">
  <img alt="Multi-skill tracking" src="https://img.shields.io/badge/Multi--skill%20tracking-98.05%25-22863A">
  <img alt="Four skill categories" src="https://img.shields.io/badge/Skills-4%20categories-467B66">
</p>

<p align="center">
  <img src="media/g1_multiskill_running.gif" alt="Unitree G1 reference-conditioned running: retargeted reference and physics-based rollout" width="100%">
  <br><sub>Running — GMR-retargeted reference (left), physics-based G1 rollout (right). Adaptive-2000, Isaac Lab / PhysX; visualization in MuJoCo.</sub>
</p>

HumanoidIL develops reusable robot learning pipelines for humanoid motor skills. The initial platform is **Unitree G1**, with large-scale parallel simulation in Isaac Lab. Current capabilities include expert demonstration collection, dataset auditing, behaviour cloning (BC), dataset aggregation (DAgger), closed-loop evaluation, human-to-G1 motion retargeting with cross-simulator kinematic validation, and physics-based reference-conditioned whole-body motion tracking across walking, running, aiming and dancing. Adaptive motion sampling, bounded exploration, checkpoint continuation and smoothness diagnostics are implemented and simulation-validated. Held-out generalization, robustness, teleoperation, generative policies and portable deployment are planned extensions.

[Results](#results-at-a-glance) · [Multi-skill tracking](#multi-skill-whole-body-motion-tracking) · [Pretrained policies](#pretrained-policies) · [Training and evaluation](#quick-start-multi-skill-tracking) · [Roadmap](#development-roadmap)

## Results at a glance

- **98.05% (251/256)** deterministic episode completion on eight training reference motions, covering four skill categories, up from **49.61%** with the transferred walking policy.
- **196.608M** multi-skill PPO training transitions along the selected policy lineage, excluding prior walking pretraining and the separate uniform-refinement experiment.
- **7.72 cm** mean root-position error; **52.24% lower** than the unrefined multi-skill PPO-2000 baseline.
- **61.82% lower** residual action acceleration and **48.22% lower** joint acceleration tracking error than Adaptive-500.
- **4.864M** raw expert demonstrations, collected using up to **2,048 parallel humanoids**.
- **7.68M** transitions in the ten-scenario BC benchmark; BC-Full achieved **99.69%** of expert mean step reward with no premature terminations in 2,560 completed episodes (seed 2028).
- **1.536M** additional expert-labelled student-induced observations over three DAgger rounds.
- **28.4% lower online imitation MSE** than BC-Full and **12.7% lower** than continued BC at the same additional optimization budget, across three independent evaluation seeds.
- **50 Hz** human-motion references for the 29-DoF G1, with sub-micrometre body-origin FK RMSE on a 149-frame smoke test.
- **64/64** completed physical motion-tracking rollouts after 2,000 PPO iterations, versus 0/64 for reference-PD; mean root-position error **8.03 cm**.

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

The running, aiming and dancing demonstrations use the final Adaptive-2000 policy. The two panels within each GIF show the kinematic reference and the simulated robot. The same policy handles all four categories; no separate skill-specific network or explicit skill label is used. See the single-motion walking demonstration [below](#single-motion-tracking-baseline).

### Method

```mermaid
flowchart LR
    H[Human BVH] --> G[GMR retargeting]
    G --> A[Motion audit and crop selection]
    A --> L[GPU motion library]
    L --> S[Adaptive motion and start sampling]
    S --> E[Parallel G1 environments]
    E --> O[Reference-conditioned observations]
    O --> P[Residual PPO actor]
    P --> C[Joint targets and PD control]
    C --> E
    E --> U[PPO updates]
    U --> P
    E --> S
```

A shared actor-critic takes 214-dimensional robot/reference observations and outputs 29 residual actions. The commanded joint positions are the next reference positions plus scaled, clipped residual actions (scale 0.25 rad), limited by the joint bounds. The policy runs at 50 Hz and physics at 200 Hz. Reference-state initialization samples independent starting windows for each environment. Adaptive sampling uses an EMA of terminal episode durations, with a uniform probability floor to retain exposure to all motions. Exploration refinement resets Gaussian standard deviations for a new warm-start, then constrains them to [0.05, 1.0] after optimizer updates. Resume restores the learned noise, Adam/LR, iteration and saved sampler state; simulator trajectories are restarted.

| Training setup | Configuration |
|---|---|
| Robot / simulator | Unitree G1 (29 actuated joints) / Isaac Lab, PhysX |
| Actor and critic | MLP, 256 → 256 → 128, ELU; actor tanh mean |
| Parallel training robots | 2,048 (plus separate deterministic video robot when enabled) |
| PPO rollout | 24 steps, 5 epochs, 4 minibatches |
| Reference library | 8 curated clips, 4,227 states at 50 Hz |
| Episode horizon | 200 steps (4 s) |
| Adaptive sampler | EMA 0.05, mixture 0.5, exponent 1, minimum duration 25 steps |
| Refined exploration | Initial std 0.5, bounds [0.05, 1.0], entropy 0.0005, initial LR 0.0001 |

### Completion benchmark

The eight references consist of two previously curated walking clips and six additional running, aiming and dancing clips. Four categories are evaluated with 32 deterministic episodes per reference, evenly distributed across valid initial frames (seed 42, 200 policy steps). Completion requires reaching the horizon without triggering the tracking termination criteria.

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

| Skill category | Walking transfer | Multi-skill PPO-2000 | Adaptive-2000 |
|---|---:|---:|---:|
| Walking | 98.44% | 100% | **100%** |
| Running | 26.56% | 32.81% | **92.19%** |
| Aiming | 0% | 76.56% | **100%** |
| Dancing | 73.44% | 100% | **100%** |

**Training progression:** multi-skill PPO-1000 (63.28%) → PPO-2000 (77.34%) → Adaptive-500 (89.06%) → Adaptive-1500 (96.48%) → Adaptive-2000 (98.05%). The matched Uniform-500 refinement achieves 87.89% (225/256), versus 89.06% (228/256) for Adaptive-500. Both start from the same unrefined PPO checkpoint with equal additional training budgets and exploration settings. The single-seed comparison does not establish statistical superiority of adaptive sampling. Longer continuation uses only the adaptive branch.

### Tracking fidelity and smoothness

| Metric | PPO-2000 | Adaptive-500 | Adaptive-1500 | Adaptive-2000 |
|---|---:|---:|---:|---:|
| Mean episode length (steps) ↑ | 181.59 | 194.73 | 199.22 | **199.77** |
| Joint position error (rad) ↓ | 0.1377 | 0.1261 | 0.1068 | **0.0980** |
| Joint velocity error (rad/s) ↓ | 2.1887 | 1.7363 | 1.2442 | **1.1297** |
| Root position error (cm) ↓ | 16.16 | 10.61 | 8.77 | **7.72** |
| Root orientation error (rad) ↓ | 0.1432 | 0.1118 | 0.0973 | **0.0962** |
| Body position error (cm) ↓ | 6.52 | 5.35 | 4.32 | **4.01** |
| Mean step reward ↑ | 4.4448 | 4.8028 | 5.0596 | **5.1424** |
| Residual action rate (s⁻¹) ↓ | — | 23.16 | 12.40 | **10.96** |
| Residual action acceleration (s⁻²) ↓ | — | 1,896.82 | 837.96 | **724.20** |
| Joint acceleration error (rad/s²) ↓ | — | 99.50 | 57.89 | **51.53** |
| Command velocity error (rad/s) ↓ | — | 5.78 | 3.10 | **2.74** |

Smoothness metrics are means of per-step, per-joint RMS quantities at 50 Hz, with reset-aware derivative histories and valid-sample counts. No additional smoothness rewards were introduced. The final policy improves these metrics, but loaded-ankle horizontal speed does not consistently decrease. Tracking-error averages are transition-weighted and can depend on survival duration.

**Scope:** 196.608M multi-skill training transitions comprise 98.304M baseline PPO transitions and 98.304M adaptive refinement transitions. They exclude walking pretraining and the separate Uniform-500 branch. The benchmark evaluates windows from the **training references**, not held-out motions. All remaining failures are on `run1_subject5`. This is a simulation result, not hardware validation, long-duration tracking validation or a claim of generalization.

See [multi-motion training](docs/MULTI_MOTION_TRAINING.md), [multi-skill data pipeline](docs/MULTISKILL.md), [adaptive refinement](docs/TRACKING_REFINEMENT.md) and [checkpoint resumption and smoothness](docs/REFINEMENT_RESUME_SMOOTHNESS.md).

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

| Kinematic smoke test | Result |
|---|---:|
| Reference frames / sampling rate | 149 / 50 Hz |
| Matched Isaac Lab / MuJoCo bodies | 34 |
| Isaac Lab body-origin FK RMSE / max | 0.487 / 1.720 µm |
| Local MuJoCo FK RMSE / max | 0.138 / 0.269 µm |
| Joint-position write/readback max error (Isaac Lab) | 0 rad |

These errors measure reproduction of the **retargeted robot reference**, not human-to-robot tracking accuracy. Playback is kinematic, with no physics integration or learned tracking policy. Geometry-aware motion quality is audited separately; physical tracking of the selected reference is evaluated below. Hardware deployment remains unvalidated. MuJoCo is used for visualization; Isaac Lab is used for numerical FK checks because kinematic-only Kit recordings showed stale mesh poses on the tested configuration.

See [retargeting](docs/MOTION_RETARGETING.md), [Isaac Lab validation](docs/MOTION_PLAYBACK.md), [MuJoCo playback](docs/MUJOCO_PLAYBACK.md), and [synchronized recording](docs/MOTION_COMPARISON.md).

### Motion quality benchmark

Four walking-labelled references (999 frames each at 50 Hz) were audited in MuJoCo 3.13.0 using identical thresholds. All four passed the checked joint position and velocity limits, but candidate support coverage ranged from 16.4% to 84.2%, and significant self-collision frames from 0% to 10.81%. These are geometric diagnostics, not evidence of force-supported contact or dynamic feasibility. `g1_walk1_subject2` was selected for the initial single-motion tracking experiment. See [diagnostic implementation](docs/MOTION_QUALITY.md) and [four-clip results](docs/MOTION_QUALITY_RESULTS.md).

## Single-motion tracking baseline

<p align="center">
  <img src="media/g1_motion_tracking.gif" alt="Retargeted G1 reference and physics-controlled G1 after 2000 PPO iterations" width="100%">
  <br><sub>Reference motion (left) and PPO-controlled G1 (right), after 2,000 training iterations. PhysX rollout rendered in MuJoCo.</sub>
</p>

A reference-conditioned residual PPO policy learns to reproduce GMR-retargeted human motion under physical constraints. The actor predicts bounded corrections to the next reference joint positions, which are executed through PD control at 50 Hz. Training uses reference-state initialization, 2,048 parallel training environments and periodic deterministic video evaluation.

| Metric | Reference-PD | PPO-500 | PPO-2000 |
|---|---:|---:|---:|
| Completed episodes ↑ | 0/64 | 50/64 | **64/64** |
| Completion rate ↑ | 0% | 78.13% | **100%** |
| Mean episode length (steps) ↑ | 50.02 | 189.38 | **200.00** |
| Root-position error (cm) ↓ | 19.37 | 25.13 | **8.03** |
| Root-orientation error (°) ↓ | 16.88 | 13.23 | **4.37** |
| Local body-position error (cm) ↓ | 4.88 | 5.49 | **3.23** |
| Mean step reward ↑ | 4.456 | 4.539 | **5.321** |

Evaluation: 64 episodes per controller, 200 control steps (4 s) per episode, seed 42, using reference frames 0–949 of `g1_walk1_subject2`. PPO-2000 was trained on approximately 98.3 million transitions. The demonstration uses the fixed reference segment beginning at frame 380. Tracking-error averages are affected by different survival durations; the results establish simulation performance on one reference motion, not generalization to unseen motions or hardware.

See [motion tracking](docs/MOTION_TRACKING.md), [periodic video evaluation](docs/PERIODIC_TRACKING_VIDEO.md) and [experiment logging](docs/TRACKING_LOGGING.md).

## Expert-policy imitation pipeline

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

Both BC and DAgger use a deterministic MLP with a frozen observation normalizer. DAgger collects labels on observations induced by the current student, aggregates them with the original dataset, and fine-tunes the student. The expert remains frozen; the student alone controls the robot during the three reported DAgger rounds.

## Validated learning stages

### Behaviour cloning

<p align="center">
  <img src="media/expert_vs_bc_e2_long.gif" alt="PPO expert and E2-long BC student" width="100%">
  <br><sub>Expert vs E2-long BC student; clean forward locomotion with sampled whole-body commands.</sub>
</p>

The student maps 1,060 observation features (10 frames × 106) to 29 raw joint actions at 50 Hz. The architecture is 1060 → 512 → 256 → 128 → 29, with ELU hidden layers and 711,197 trainable parameters. BC-Full uses 4,095,988 retained training samples and 20,000 optimizer updates; validation MSE is 0.003270.

See [BC implementation](docs/BC.md), [BC results](docs/BC_RESULTS.md), and [closed-loop evaluation](docs/CLOSED_LOOP.md).

### Interactive imitation learning (DAgger)

Starting from BC-Full, three rounds each collect 512,000 expert-labelled student observations under default randomization, then apply 2,500 supervised updates. DAgger-3 uses 5,631,988 aggregate training samples. Continued BC-3 receives the same 7,500 additional optimizer updates using only the original data.

Independent evaluation (seeds 2029–2031, sampled commands, default randomization, 768,000 transitions per policy):

| Metric | BC-Full | Continued BC-3 | DAgger-3 |
|---|---:|---:|---:|
| Online imitation MSE ↓ | 0.006895 ± 0.000122 | 0.005653 ± 0.000111 | **0.004934 ± 0.000030** |
| Mean P99.9 transition MSE ↓ | 0.121531 | 0.096159 | **0.081188** |
| Maximum transition MSE ↓ | 13.402944 | 15.414317 | **0.516603** |
| Premature terminations | 2 | 2 | 2 |
| Mean step reward ↑ | 0.073401 | 0.073634 | **0.073770** |

DAgger reduces imitation error on its own visited observations, including the upper tail, without an observed reduction in failure count on these seeds. Mean ± sample standard deviation is computed across seeds; percentile means are not pooled quantiles. Results are simulation-only, from one training lineage per method, and do not establish hardware safety or general robustness.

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

Use the GMR host environment for retargeting and audit, then the configured Isaac Lab Docker environment for physical training. The original eight-clip training manifest is `datasets/motion/multiskill_v1/curated_221/library_train.json`. See [motion retargeting](#quick-start-human-motion-retargeting) and [multi-motion setup](docs/MULTI_MOTION_TRAINING.md) to generate the initial two-walking-motion seed library, `datasets/motion/library_curated.json`.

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

Keep the original manifest and generated references private. Curation depends on source hashes, versions and audit results; regenerating clips is not guaranteed to reproduce byte-identical arrays. Exact checkpoint evaluation/resume requires the original reference/skeleton hashes, paths, motion order and crops from its contract. For compatible but regenerated or changed references, `--transfer-eval` explicitly permits a different library; report such evaluations separately. A complete held-out manifest was not produced by the initial curation because the walking holdout quota was unmet.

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

This evaluates deterministic means (no sampled exploration noise). It produces per-motion and overall metrics, per-episode outcomes and motion-library provenance (`metrics.json`, `episodes.json`, `library.json`, `run.json`). Switch `--checkpoint` and the output directory to compare the other policies. For a reference-PD baseline use `--mode pd` without `--checkpoint`. The exact-match contract protects against accidentally evaluating on a different reference library.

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

The reported baseline ran in two 1,000-iteration stages with checkpoint resumption. The command above requests the same training budget in one invocation, not an exact reproduction of the simulator resets between stages. Checkpoints are numbered from zero. Inspect the generated run directory for `model_1999.pt`.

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

Omit `--adaptive-sampling` for the matched uniform-refinement control. Use a separate run name. With the current trainer, newly trained refinement checkpoints contain embedded sampler state, unlike the historical Adaptive-500 model. TensorBoard is the default logger; use `--logger tensorboard` instead of `--logger wandb` if W&B is not configured. Periodic videos require the matching GMR MJCF and mesh assets (`--video-model` if needed); disable periodic video with `--video-interval 0`.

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

The final checkpoint is `model_1999.pt`. Resume does not reset exploration parameters or Adam moments. The legacy Adaptive-500 checkpoint can only restore its sampler via the original completed-run `run.json` and `sampling_final.json` using `--allow-legacy-sampler-resume`; see [resumption documentation](docs/REFINEMENT_RESUME_SMOOTHNESS.md). Neither legacy nor current resume is a bitwise restoration of simulator trajectories and global RNG state.

Periodic evaluation uses a separate frozen deterministic actor on an extra robot, cycles through the motion library, captures actual pre-reset physical trajectories, and renders comparison videos in MuJoCo. It is excluded from PPO experience and training smoothness statistics. See [periodic recording](docs/PERIODIC_TRACKING_VIDEO.md) and [tracking refinement](docs/TRACKING_REFINEMENT.md) for logging and diagnostics.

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

The raw expert dataset contains 4,096,000 training, 512,000 validation and 256,000 clean-test transitions. One 12-step training episode was excluded by numerical audit; the validation and test splits were retained unchanged. Raw NPZ shards and processed memory-mapped NPY arrays are generated locally and excluded from Git. DAgger rounds are stored separately and aggregated without duplicating the original data.

| Documentation | Content |
|---|---|
| [Expert dataset metadata](docs/datasets/g1_expert_v1/) | Collection provenance and joint mappings |
| [Behaviour cloning](docs/BC.md) | Data preparation, architecture, training and offline evaluation |
| [BC results](docs/BC_RESULTS.md) | Scaling experiments and multi-command evaluation |
| [Closed-loop evaluation](docs/CLOSED_LOOP.md) | Simulator playback and diagnostics |
| [Video comparison](docs/COMPARISON.md) | Recording and comparison workflow |
| [DAgger](docs/DAGGER.md) | Collection, aggregation and matched training controls |
| [DAgger results](docs/DAGGER_RESULTS.md) | Three-round and independent-seed results |
| [BC benchmark script](scripts/benchmark_bc.sh) | Reproduce the ten-scenario protocol |
| [Motion retargeting](docs/MOTION_RETARGETING.md) | GMR installation, BVH processing, trajectory schema and audits |
| [Isaac Lab reference validation](docs/MOTION_PLAYBACK.md) | Named joint/body mapping and FK parity |
| [MuJoCo playback](docs/MUJOCO_PLAYBACK.md) | Local visualization and offline mesh recording |
| [Human/G1 comparison](docs/MOTION_COMPARISON.md) | Synchronized skeleton and robot mesh video |
| [Motion quality](docs/MOTION_QUALITY.md) | Geometry-aware contact, slip, penetration and collision audits |
| [Motion quality results](docs/MOTION_QUALITY_RESULTS.md) | Four-clip benchmark and initial reference selection |
| [Motion tracking](docs/MOTION_TRACKING.md) | Reference-conditioned residual PPO |
| [Periodic tracking video](docs/PERIODIC_TRACKING_VIDEO.md) | Deterministic evaluation and synchronized recordings |
| [Tracking logging](docs/TRACKING_LOGGING.md) | Experiment logging and run management |
| [Multi-motion training](docs/MULTI_MOTION_TRAINING.md) | GPU library, crop selection, multi-motion PPO and balanced evaluation |
| [Multi-skill pipeline](docs/MULTISKILL.md) | Batch retargeting, skill-balanced curation and evaluation |
| [Tracking refinement](docs/TRACKING_REFINEMENT.md) | Adaptive sampling, exploration bounds and training diagnostics |
| [Refinement resume and smoothness](docs/REFINEMENT_RESUME_SMOOTHNESS.md) | Learning-state restoration and reset-aware motion derivatives |

## Development roadmap

- [x] **M1 — Behaviour cloning and DAgger**
  - [x] Isaac Lab 3.0 migration and frozen expert inference
  - [x] Parallel expert demonstration collection and trajectory auditing
  - [x] Dataset statistical analysis, preprocessing and memory-mapped loading
  - [x] Deterministic BC, dataset/optimization scaling and validation
  - [x] Closed-loop evaluation and synchronized video comparison
  - [x] Online disagreement and multi-command robustness benchmark
  - [x] DAgger and matched continued-BC controls
  - [x] Independent-seed DAgger evaluation
- [x] **M2 — Human motion retargeting** (core pipeline and diagnostic benchmark complete)
  - [x] LAFAN1 BVH preprocessing and GMR integration
  - [x] Named G1 reference schema, 50 Hz resampling and initial trajectory audits
  - [x] Isaac Lab / MuJoCo kinematic FK validation
  - [x] Local MuJoCo mesh playback and synchronized comparison recording
  - [x] Geometry-aware contact, sliding, penetration and collision diagnostics
  - [x] Four-clip comparative quality benchmark
- [ ] **M3 — Whole-body motion tracking**
  - [x] Reference selection and single-motion reference-conditioned residual PPO
  - [x] Checkpoint continuation and periodic video evaluation
  - [x] Consolidated single-motion physical tracking evaluation
  - [x] GPU-vectorized multi-motion library and independent reference-state initialization
  - [x] Batch retargeting, skill-balanced curation and shared multi-skill PPO
  - [x] Adaptive motion sampling and bounded exploration
  - [x] Refinement checkpoint continuation and reset-aware motion smoothness diagnostics
  - [x] Deterministic training-library benchmark (251/256 completed)
  - [ ] Held-out source-motion evaluation and longer-horizon tracking
  - [ ] Robustness and domain randomization
- [ ] **M4 — Human teleoperation:** pose estimation, retargeting and interactive demonstration recording.
- [ ] **M5 — Scalable demonstration datasets:** batch ingestion, multi-source integration, augmentation and standardized export.
- [ ] **M6 — Advanced imitation learning:** temporal policies, action chunking, diffusion, flow matching and RL fine-tuning.
- [ ] **Portable deployment:** policy export, runtime integration and deployment validation.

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

The table describes the Isaac Lab training environment. Motion retargeting has also been run in a separate GMR `uv` environment (Python 3.13) on the GCP host, with MuJoCo playback on a local Ubuntu 22.04 desktop. Cross-simulator kinematic consistency has been verified for the smoke-test motion; dynamic policy evaluation in MuJoCo, ONNX Runtime and [LeggedRuntime](https://github.com/anubhav1772/LeggedRuntime) remains planned.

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
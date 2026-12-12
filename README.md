<h1 align="center">HumanoidIL</h1>

<p align="center">
  <strong>A modular humanoid imitation learning framework for learning whole-body motor skills from expert policies, human motion and teleoperation.</strong>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="Isaac Lab 3.0" src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?logo=nvidia&amp;logoColor=white">
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree%20G1-467B66">
  <img alt="4.864M demonstrations" src="https://img.shields.io/badge/Demonstrations-4.864M-0078D4">
  <img alt="Behaviour cloning" src="https://img.shields.io/badge/BC-Validated-22863A">
</p>

<p align="center">
  <img src="media/expert_vs_bc_e2_long.gif" alt="RL expert on the left and E2-long behaviour cloning student on the right walking in Isaac Lab" width="100%">
  <br><sub>RL expert (left) vs. BC student E2-long (right). Synchronized excerpt of a clean forward-locomotion rollout, with sampled whole-body commands.</sub>
</p>

HumanoidIL is a modular robot learning framework for acquiring humanoid motor skills from expert policies and, in future milestones, human motion and teleoperation demonstrations. The initial platform is **Unitree G1**, with large-scale parallel simulation in Isaac Lab.

The current implementation covers expert data collection, dataset auditing, offline behaviour cloning, closed-loop policy evaluation and expert–student disagreement analysis. The next milestone is DAgger, followed by human motion retargeting, generative action policies and portable deployment.

## Results at a glance

- **4.864 million** raw expert observation–action pairs; up to **2,048 parallel humanoids** during collection.
- **0 premature terminations in 2,560 completed episodes** for the full-data BC student across ten simulation scenarios.
- **99.69% of expert mean step reward** over the same benchmark protocol.
- **30.0% lower pooled online imitation MSE** for BC-Full than E2-long.

These are simulation results from one evaluation seed, not guarantees of hardware safety or general deployment reliability.

## Learning pipeline

```mermaid
flowchart LR
    E[Pretrained RL expert] --> C[Parallel data collection]
    C --> D[Audit and prepare dataset]
    D --> B[Offline behaviour cloning]
    B --> S[Independent student policy]
    S --> R[Closed-loop simulation]
    E -. Expert labels .-> M[Online disagreement]
    R --> M
    M -. Next milestone .-> A[DAgger]
```

The expert is a frozen TorchScript policy. The student learns from stored demonstrations without interacting with the simulator during BC training. At evaluation time, the student independently produces joint actions from the live observation history; only its own actions control the robot. The expert can optionally provide labels for disagreement analysis without controlling the student rollout.

## Behaviour cloning

The deterministic student maps a 10-frame observation history to 29 raw joint actions. It uses a frozen train-only observation normalizer, ELU hidden layers and a linear output layer.

| Parameter | Configuration |
|---|---|
| Actor input | 1,060 (10 × 106) |
| Hidden dimensions | 512 → 256 → 128 |
| Actor output | 29 |
| Trainable parameters | 711,197 |
| Objective | Mean squared expert-action error |
| Optimizer | AdamW |
| Learning rate / weight decay | 3e-4 / 1e-5 |
| Batch size / gradient norm limit | 4,096 / 1.0 |
| Normalization | Frozen statistics of retained training split |
| Policy frequency / physics frequency | 50 Hz / 200 Hz |

### Offline validation

All experiments use the same 512,000-transition validation split. Checkpoints are selected by validation MSE.

| Experiment | Training samples | Epochs | Updates | MSE ↓ | RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| E1 | 102,400 | 20 | 500 | 0.022346 | 0.149485 |
| E1-long | 102,400 | 100 | 2,500 | 0.008362 | 0.091442 |
| E2 | 512,000 | 20 | 2,500 | 0.007438 | 0.086243 |
| E2-long | 512,000 | 100 | 12,500 | 0.003946 | 0.062821 |
| **BC-Full** | **4,095,988** | **20** | **20,000** | **0.003270** | **0.057186** |

E2 improves offline imitation relative to E1-long at the same optimization budget, but has worse initial closed-loop stability. Additional optimization in E2-long eliminates observed premature terminations in the forward benchmark. BC-Full further reduces imitation error, although its training budget and dataset size both increase.

### Closed-loop benchmark

Three policies, ten command scenarios, 128 environments and 2,000 steps per rollout: **7.68 million evaluated transitions** in total. Whole-body commands remain sampled. The scenarios cover standing, slow/nominal/fast forward walking, backward walking, lateral walking, turning, combined motion, random commands with reduced perturbations, and random commands under default randomization.

| Metric | RL expert | E2-long | BC-Full |
|---|---:|---:|---:|
| Evaluated transitions | 2,560,000 | 2,560,000 | 2,560,000 |
| Completed episodes | 2,560 | 2,560 | 2,560 |
| Premature terminations ↓ | 0 | 4 | **0** |
| Timeout fraction among completed episodes ↑ | 100% | 99.84% | **100%** |
| Mean step reward ↑ | 0.075440 | 0.074759 | **0.075205** |
| Pooled planar velocity RMSE (m/s) ↓ | 0.118610 | 0.120553 | 0.123828 |
| Pooled yaw-rate RMSE (rad/s) ↓ | 0.221556 | 0.217840 | 0.221366 |
| Pooled online imitation MSE ↓ | — | 0.006746 | **0.004723** |

BC-Full maintains near-expert task performance and reduces online disagreement in every scenario relative to E2-long. Its planar tracking error is slightly higher when pooled across scenarios. The four E2-long premature terminations occur under default randomization; the four unfinished episodes are excluded from the timeout fraction.

<details>
<summary><strong>Online imitation MSE by scenario</strong></summary>

| Scenario | E2-long | BC-Full |
|---|---:|---:|
| Standing | 0.006088 | 0.003927 |
| Slow | 0.007345 | 0.005323 |
| Forward | 0.005257 | 0.003788 |
| Fast | 0.006648 | 0.004884 |
| Backward | 0.005468 | 0.004063 |
| Lateral | 0.005439 | 0.004107 |
| Turn | 0.009108 | 0.005785 |
| Combined | 0.005240 | 0.003998 |
| Random clean | 0.006396 | 0.004688 |
| Random default | 0.010473 | 0.006666 |

</details>

Online disagreement is measured by querying the frozen expert on the student's own pre-step observations. It does not compare actions at different points on separate trajectories. Under default randomization, E2-long shows much higher disagreement in the one-second windows preceding failure than outside them; this motivates DAgger but does not establish causality.

Benchmark data: [rollout summaries](docs/benchmarks/g1_bc_v1/benchmark_summary.csv) · [joint-wise disagreement](docs/benchmarks/g1_bc_v1/benchmark_joints.csv).

**Evaluation limitations:** seed 2028 only; `--clean` removes selected perturbations, not all randomization. Pooled metrics weight transitions equally, and timeout fractions exclude unfinished episodes. Tracking metrics use body-frame velocities and may differ from the expert reward's reference frames. Zero observed failures is not proof of robustness. The clean held-out test result is not reported here.

## Pretrained checkpoints

| Policy | Checkpoint | Format |
|---|---|---|
| RL expert | [`checkpoints/g1/expert/policy.pt`](checkpoints/g1/expert/policy.pt) | TorchScript |
| BC-Full | [`checkpoints/g1/student/bc_full.pt`](checkpoints/g1/student/bc_full.pt) | PyTorch BC checkpoint |

See the [student model card](checkpoints/g1/student/README.md) for checkpoint identity, architecture, input/output contract and limitations. The student checkpoint contains the frozen normalizer and model parameters; it requires no demonstration dataset for simulation playback.

## Quick start

Run from the repository root using a configured Isaac Lab 3.0 environment. On the tested Docker setup, activate the virtual environment before invoking the Isaac Lab launcher. Adjust the installation paths for other systems.

```bash
source /opt/isaaclab-venv/bin/activate
ISAACLAB_ROOT=/workspace/isaaclab
```

### Run the pretrained student

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p -m humanoid_il.scripts.bc.play_bc \
    --checkpoint checkpoints/g1/student/bc_full.pt \
    --output outputs/closed_loop/bc_full_demo \
    --num_envs 128 --steps 2000 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 --visualizer none
```

For online expert disagreement, add `--expert-disagreement`. For original sampled commands and default randomization, omit both `--velocity` and `--clean`. Use a fresh output directory for each run.

### Run the original expert

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p -m humanoid_il.scripts.bc.play_bc \
    --policy expert --checkpoint checkpoints/g1/expert/policy.pt \
    --output outputs/closed_loop/expert_demo \
    --num_envs 128 --steps 2000 --seed 2028 \
    --clean --velocity 0.5 0.0 0.0 --visualizer none
```

For native video recording, use `--num_envs 1 --steps 1005 --record-video --video-steps 1000 --video-stride 2` and omit `--visualizer none`. The comparison utility also produces labeled side-by-side MP4/GIF, local HTML reports and optional W&B logging; see [comparison documentation](docs/COMPARISON.md).

## Expert demonstration dataset

The dataset is generated by a pretrained, command-conditioned whole-body RL expert in parallel G1 environments. Each observation includes proprioception, locomotion and whole-body commands, and previous actions.

| Metric | Training | Validation | Clean test |
|---|---:|---:|---:|
| Environments | 2,048 | 256 | 128 |
| Policy steps | 2,000 | 2,000 | 2,000 |
| Raw transitions | 4,096,000 | 512,000 | 256,000 |
| Completed episodes (raw) | 4,096 | 512 | 256 |
| Premature terminations (raw) | 1 | 0 | 0 |
| Retained transitions | 4,095,988 | 512,000 | 256,000 |
| Collection seed | 42 | 123 | 2027 |
| Randomization | Default | Default | Reduced |

**4,863,988 retained transitions.** One 12-step training episode was excluded after an explicit numerical-action audit. Validation and test splits were left unchanged. Raw observations and expert actions are not additionally normalized in the dataset loader; the frozen model normalizer is applied at inference and training.

The raw NPZ shards store `observation`, `expert_action`, `executed_action`, `reward`, `done`, `timeout`, `episode_id`, `episode_step`, `env_id` and `teacher_control`. Processed NPY arrays are memory-mapped, with observation/action ordering, source metadata and normalization provenance recorded. The dataset itself is excluded from version control.

See [collection metadata](docs/datasets/g1_expert_v1/) for split configuration, expert identity and joint mappings. The expert action scale is 0.25, control decimation is four, and episode duration is 20 seconds.

### Reproduce the training pipeline

Collect the training split (adapt environment count, seed and output for the other splits as recorded above; use `--clean` for the clean test):

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p -m humanoid_il.scripts.expert.collect_expert \
    --task g1_loco --checkpoint checkpoints/g1/expert/policy.pt \
    --num_envs 2048 --steps 2000 --chunk_steps 50 --seed 42 \
    --visualizer none --output datasets/expert/train
```

Audit all three splits and prepare the dataset with `humanoid_il.scripts.analyze_dataset` and `humanoid_il.scripts.prepare_dataset`. Review the generated audit manifest before approving any exclusions; do not blindly reuse an episode ID from a different collection. The expected processed dataset root is `datasets/processed/g1_expert_v1`.

Train BC-Full offline, without launching Isaac Sim:

```bash
/opt/isaaclab-venv/bin/python -m humanoid_il.scripts.bc.train_bc \
    --config configs/bc/g1_mlp.yaml \
    --output outputs/bc/g1_bc_full \
    --batch-size 4096 --epochs 20 --logger wandb
```

Use `--logger none` for local-only logging. Evaluate with `humanoid_il.scripts.bc.evaluate_bc` on the matching processed dataset. See [BC documentation](docs/BC.md) for configuration and evaluation details.

The [benchmark script](scripts/benchmark_bc.sh) reproduces the ten-scenario protocol using the original training output paths for E2-long and BC-Full. It requires both students' checkpoints, not just the published BC-Full file. `RESUME=1` skips verified complete rollouts; use `DISAGREEMENT=1` for expert labeling during student evaluation.

## Development roadmap

- [ ] **Behaviour cloning and DAgger**
  - [x] Isaac Lab 3.0 migration and frozen expert inference
  - [x] Parallel expert demonstration collection and trajectory auditing
  - [x] Dataset statistical analysis, preprocessing and memory-mapped loading
  - [x] Deterministic BC, dataset/optimization scaling and validation
  - [x] Closed-loop evaluation and synchronized video comparison
  - [x] Online disagreement and multi-command robustness benchmark
  - [ ] DAgger and matched continued-BC control
  - [ ] Reduced-observation distillation, policy export and deployment
- [ ] **Human motion retargeting:** motion datasets, skeleton preprocessing, embodiment retargeting and visualization.
- [ ] **Whole-body motion tracking:** reference-conditioned RL, multi-skill learning and robustness.
- [ ] **Human teleoperation:** pose estimation, retargeting and interactive demonstration recording.
- [ ] **Scalable demonstration datasets:** multi-source integration, augmentation and standardized export.
- [ ] **Advanced imitation learning:** temporal policies, action chunking, diffusion, flow matching and RL fine-tuning.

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

Cross-simulator evaluation with MuJoCo, ONNX Runtime and [LeggedRuntime](https://github.com/anubhav1772/LeggedRuntime) is planned. Other hardware/software configurations have not been systematically tested.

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
  <img alt="DAgger" src="https://img.shields.io/badge/DAgger-Validated-22863A">
</p>

<p align="center">
  <img src="media/expert_vs_bc_vs_dagger.gif" alt="Three-way comparison of PPO expert, BC-Full and DAgger-3 in Isaac Lab" width="100%">
  <br><sub>PPO expert (left), BC-Full (centre), DAgger-3 (right). Qualitative forward-locomotion comparison.</sub>
</p>

HumanoidIL develops reusable robot learning pipelines for humanoid motor skills. The initial platform is **Unitree G1**, with large-scale parallel simulation in Isaac Lab. Current capabilities include expert demonstration collection, dataset auditing, behaviour cloning (BC), dataset aggregation (DAgger), and closed-loop evaluation. Human motion retargeting, motion tracking, teleoperation, generative policies and portable deployment are planned extensions.

## Results at a glance

- **4.864M** raw expert demonstrations, collected using up to **2,048 parallel humanoids**.
- **7.68M** transitions in the ten-scenario BC benchmark; BC-Full achieved **99.69%** of expert mean step reward with no premature terminations in 2,560 completed episodes (seed 2028).
- **1.536M** additional expert-labelled student-induced observations over three DAgger rounds.
- **28.4% lower online imitation MSE** than BC-Full and **12.7% lower** than continued BC at the same additional optimization budget, across three independent evaluation seeds.

## Learning pipeline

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

The student checkpoints contain the frozen normalizer, architecture and runtime contract; no demonstration data are needed for simulation playback. See the [student model card](checkpoints/g1/student/README.md).

## Quick start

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

## Development roadmap

- [ ] **M1 — Behaviour cloning and DAgger**
  - [x] Isaac Lab 3.0 migration and frozen expert inference
  - [x] Parallel expert demonstration collection and trajectory auditing
  - [x] Dataset statistical analysis, preprocessing and memory-mapped loading
  - [x] Deterministic BC, dataset/optimization scaling and validation
  - [x] Closed-loop evaluation and synchronized video comparison
  - [x] Online disagreement and multi-command robustness benchmark
  - [x] DAgger and matched continued-BC controls
  - [x] Independent-seed DAgger evaluation
  - [ ] Reduced-observation distillation, policy export and deployment
- [ ] **M2 — Human motion retargeting:** motion datasets, skeleton preprocessing, embodiment retargeting and visualization.
- [ ] **M3 — Whole-body motion tracking:** reference-conditioned RL, multi-skill learning and robustness.
- [ ] **M4 — Human teleoperation:** pose estimation, retargeting and interactive demonstration recording.
- [ ] **M5 — Scalable demonstration datasets:** multi-source integration, augmentation and standardized export.
- [ ] **M6 — Advanced imitation learning:** temporal policies, action chunking, diffusion, flow matching and RL fine-tuning.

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

<h1 align="center">HumanoidIL</h1>

<p align="center">
  <strong>A modular humanoid imitation learning framework for learning whole-body motor skills from expert policies, human motion and teleoperation.</strong>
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
  <img alt="Motion tracking" src="https://img.shields.io/badge/Motion%20Tracking-64%2F64-22863A">
</p>

<p align="center">
  <img src="media/expert_vs_bc_vs_dagger.gif" alt="Three-way comparison of PPO expert, BC-Full and DAgger-3 in Isaac Lab" width="100%">
  <br><sub>PPO expert (left), BC-Full (centre), DAgger-3 (right). Qualitative forward-locomotion comparison.</sub>
</p>

HumanoidIL develops reusable robot learning pipelines for humanoid motor skills. The initial platform is **Unitree G1**, with large-scale parallel simulation in Isaac Lab. Current capabilities include expert demonstration collection, dataset auditing, behaviour cloning (BC), dataset aggregation (DAgger), closed-loop evaluation, human-to-G1 motion retargeting with cross-simulator kinematic validation, and physics-based reference-conditioned whole-body motion tracking. Multi-motion tracking, teleoperation, generative policies and portable deployment are planned extensions.

## Results at a glance

- **4.864M** raw expert demonstrations, collected using up to **2,048 parallel humanoids**.
- **7.68M** transitions in the ten-scenario BC benchmark; BC-Full achieved **99.69%** of expert mean step reward with no premature terminations in 2,560 completed episodes (seed 2028).
- **1.536M** additional expert-labelled student-induced observations over three DAgger rounds.
- **28.4% lower online imitation MSE** than BC-Full and **12.7% lower** than continued BC at the same additional optimization budget, across three independent evaluation seeds.

- **50 Hz** human-motion references for the 29-DoF G1, with sub-micrometre body-origin FK RMSE on a 149-frame smoke test.
- **64/64** completed physical motion-tracking rollouts after 2,000 PPO iterations, versus 0/64 for reference-PD; mean root-position error **8.03 cm**.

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

## Whole-body motion tracking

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
  - [ ] GPU-vectorized multi-motion library and multi-skill learning
  - [ ] Robustness and unseen-motion evaluation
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

Human motion retargeting uses [General Motion Retargeting (GMR)](https://github.com/YanjieZe/GMR), distributed under the MIT licence. Human motion-capture sequences are sourced from the [Ubisoft La Forge Animation Dataset (LAFAN1)](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The original dataset and generated reference arrays are not distributed with this repository. Motion demonstrations are intended for non-commercial research and education; redistribution of adapted data or media remains subject to the source licence and applicable permissions.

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
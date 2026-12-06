# HumanoidIL

A modular humanoid imitation learning framework for acquiring whole-body motor skills from expert policies, human motion datasets and teleoperation.

HumanoidIL explores demonstration-driven robot learning through behaviour cloning, interactive imitation learning, privileged policy distillation, human-to-humanoid motion retargeting, whole-body motion tracking and generative action policies.

The project uses Unitree G1 as its initial humanoid platform, with Isaac Lab for large-scale simulation and policy training, and MuJoCo and LeggedRuntime for policy evaluation and deployment.

## Objectives

- Learn humanoid motor skills from expert and human-generated demonstrations.
- Develop reusable behaviour cloning and DAgger implementations.
- Retarget human motion datasets to humanoid robot embodiments.
- Enable dynamically feasible whole-body motion tracking.
- Develop real-time human-to-humanoid teleoperation.
- Build scalable demonstration collection and dataset generation pipelines.
- Investigate generative imitation learning and hybrid IL–RL approaches.
- Support portable policy deployment across simulation environments.

## Development Roadmap

- [ ] M1 — Behaviour cloning and DAgger
  - [ ] Expert policy interface
  - [ ] Parallel demonstration collection
  - [ ] Unified dataset representation
  - [ ] Behaviour cloning
  - [ ] DAgger
  - [ ] Privileged teacher–student learning
  - [ ] Closed-loop evaluation and policy export

- [ ] M2 — Human motion retargeting
  - [ ] Human motion dataset integration
  - [ ] Skeleton representation and preprocessing
  - [ ] Human-to-humanoid motion retargeting
  - [ ] Motion visualization and validation

- [ ] M3 — Whole-body motion tracking
  - [ ] Reference-conditioned control
  - [ ] Reinforcement learning-based motion tracking
  - [ ] Multi-skill learning
  - [ ] Robustness evaluation

- [ ] M4 — Human teleoperation
  - [ ] Human pose estimation
  - [ ] Real-time motion retargeting
  - [ ] Whole-body teleoperation
  - [ ] Interactive demonstration recording

- [ ] M5 — Scalable demonstration datasets
  - [ ] Multi-source demonstration integration
  - [ ] Parallel demonstration generation
  - [ ] Dataset augmentation
  - [ ] Dataset validation and statistics
  - [ ] Standardized dataset export

- [ ] M6 — Advanced imitation learning
  - [ ] Temporal imitation policies
  - [ ] Action Chunking Transformer
  - [ ] Diffusion Policy
  - [ ] Flow Matching Policy
  - [ ] Imitation learning with RL fine-tuning

## Technology Stack

- Python
- PyTorch
- Isaac Lab
- MuJoCo
- Unitree G1
- ONNX
- LeggedRuntime

## Project Status

Under active development. The initial milestone focuses on learning humanoid locomotion through expert demonstrations, behaviour cloning and interactive imitation learning. Subsequent milestones extend the framework towards human motion imitation, whole-body teleoperation and scalable demonstration-driven robot learning.

# Behaviour Cloning — experimental results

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

Benchmark data: [rollout summaries](benchmarks/g1_bc_v1/benchmark_summary.csv) · [joint-wise disagreement](benchmarks/g1_bc_v1/benchmark_joints.csv).

**Evaluation limitations:** seed 2028 only; `--clean` removes selected perturbations, not all randomization. Pooled metrics weight transitions equally, and timeout fractions exclude unfinished episodes. Tracking metrics use body-frame velocities and may differ from the expert reward's reference frames. Zero observed failures is not proof of robustness. The clean held-out test result is not reported here.


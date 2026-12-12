# Unitree G1 — pretrained imitation policies

`bc_full.pt` is the original best-validation checkpoint from the full-data behaviour cloning experiment. It is a PyTorch checkpoint, not a TorchScript export. Keep its embedded normalization buffers and training contract intact. The simulator playback loader uses `restore_model()` in `humanoid_il/scripts/bc/common.py`.

## Provenance

| Field | Value |
|---|---|
| Training run | `outputs/bc/g1_bc_full` |
| Source file | `outputs/bc/g1_bc_full/checkpoints/best.pt` |
| Checkpoint format | `humanoidil_bc_checkpoint_v1` |
| Expected SHA-256 (as evaluated) | `370c3dbdd0b6400bdbd6461c51f907886b264c3d53a3351de9fe3aaf9600c7c1` |
| Expert SHA-256 | `3e0becf0cf5f20c9426d737c51fac001122c2496a82beda50e59c84b2d93aadf` |
| Training samples | 4,095,988 |
| Validation samples | 512,000 |
| Training seed | 42 |
| Training budget | 20 epochs / 20,000 optimizer updates |
| Network | 1060 → 512 → 256 → 128 → 29 (ELU, linear output) |
| Normalization | Frozen full-train statistics inside the checkpoint |
| Validation MSE / RMSE | 0.003270 / 0.057186 |
| Policy timestep | 0.02 s |
| Action scale | 0.25 (applied by the original environment) |

The model predicts raw action values in the checkpoint's action-joint order. Inputs must match the original actor observation semantics, history length/order, scaling and joint ordering. Observation and action joint orders are not necessarily identical. No additional normalization or PD control is performed by the model itself.

## Evaluation

The student completed 2,560 episodes with zero premature terminations in the ten-scenario simulation benchmark (seed 2028, 2,560,000 transitions). Pooled online imitation MSE was 0.004723. See the [benchmark data](../../../docs/benchmarks/g1_bc_v1/benchmark_summary.csv) and [repository README](../../../README.md) for details.

This checkpoint has not been validated for physical robot deployment. Zero observed failures in the tested simulation scenarios is not a safety guarantee. Use the original G1 environment and its runtime contract checks for playback. Held-out test metrics are not included because no verified test result was supplied for this release.

## DAgger-3

`dagger_03.pt` is copied from `outputs/dagger/g1_iter_03/checkpoints/last.pt`, the fixed-budget third-round endpoint initialized from BC-Full. It uses the same architecture, normalizer and action contract. Three rounds of 512,000 student-induced labels yield 5,631,988 aggregate training samples; 7,500 additional AdamW updates at learning rate 1e-4 and batch size 4096. Validation MSE: 0.002975. Across seeds 2029–2031, online MSE was 0.004934 ± 0.000030, with two premature terminations in 768 completed episodes. See [DAgger results](../../../docs/DAGGER_RESULTS.md).

Check the published file's SHA-256 against the evaluated `run.json` checkpoint hash before release. No physical robot validation is claimed.

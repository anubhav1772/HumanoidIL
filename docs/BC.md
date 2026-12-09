# HumanoidIL — Behaviour cloning (M1)

Offline supervised baseline for Unitree G1 using the existing processed demonstrations and deterministic MLP. No simulator or expert inference is needed during BC training. Copy the new `humanoid_il/algorithms/`, `humanoid_il/scripts/bc/`, `configs/bc/`, `tests/test_behavior_cloning.py` and this document into the existing repository; retain the previously installed dataset and student model modules.

## 1. Data contract

- Processed root: `datasets/processed/g1_expert_v1`.
- Train: 4,095,988 rows (episode 3774 excluded); validation: 512,000 randomized rows; test: 256,000 clean rows.
- Observation: 10 frames of 106 stored policy features, oldest to newest; 1,060 floats in total.
- Target: 29 raw expert action values in action-joint order (not necessarily observation-joint order).
- No reordering, extra clipping, action normalization, augmentation or reward weighting.
- `ExpertDataset` uses read-only memory-mapped arrays. Fixed-seed subsets are nested prefixes of a permutation. The minibatch sampler reshuffles the selected rows each epoch; the final incomplete batch is retained.
- Training checks metadata compatibility for all splits and distinct source run IDs; the checkpoint stores metadata and normalization-file SHA-256 digests. These are provenance checks, not hashes of the entire array contents. Keep the dataset immutable.
- Test features and labels are not used for fitting or model selection. Only metadata and array headers of the test split are checked during training.

## 2. Objective and optimization

The model is $\hat a_i=\pi_\theta(o_i)$, including its fixed observation normalizer. For a minibatch of $B$ rows and $d_a=29$ actions:

$$
\mathcal L(\theta)=\frac{1}{Bd_a}\sum_{i=1}^B\sum_{j=1}^{d_a}(\hat a_{ij}-a^E_{ij})^2.
$$

Under independent fixed-variance Gaussian label noise this is proportional to the negative log-likelihood, up to constants. Here it is simply the deterministic supervised baseline. The gradient with respect to a predicted output is $2(\hat a_{ij}-a^E_{ij})/(Bd_a)$. Large errors can dominate the squared loss; the dataset audit is therefore important. Unweighted MSE may emphasize high-variance joints, so always examine per-joint errors as well.

One update:

```python
optimizer.zero_grad(set_to_none=True)
prediction = model(obs)
loss = torch.nn.functional.mse_loss(prediction, target)
loss.backward()
grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
optimizer.step()
```

`BehaviorCloning.update()` implements the above, checking shapes and finite loss. For gradient vector $g$, clipping approximately applies $g\leftarrow g\min(1,c/\|g\|_2)$ with $c=1$ and numerical safeguards. The logged norm is pre-clipping. AdamW uses adaptive first/second gradient moments and decoupled weight decay; this is not the same as adding an L2 penalty to Adam's loss. Clipping the gradient is different from clipping raw actions. Validation uses `model.eval()` and `torch.inference_mode()`; it never calls `optimizer.step()`.

## 3. Configuration

| Parameter | Default |
|---|---|
| Hidden widths | 512, 256, 128 (ELU) |
| Output | Linear, raw action |
| Optimizer | AdamW |
| Learning rate | 0.0003 (constant) |
| Weight decay | 0.00001 |
| Maximum global gradient norm | 1.0 |
| Batch size | 4096 |
| Epochs | 20 |
| Precision | FP32; highest FP32 matmul precision |
| Seed | 42 |
| Loader workers | 0 |
| Experiment tracking | W&B by default; TensorBoard, both, or none |
| Model selection | Lowest validation MSE among trained epochs |

The default `normalization_scope: full_train` reuses the finalized artifact, even for small training subsets. For strict data-budget ablations use `--normalization-scope subset_train` to fit observation statistics exclusively on the exact selected subset. That option uses float64 streaming population moments, converts to float32 in the existing normalizer, and is saved in the checkpoint. No validation/test values are used in either case. Record the choice and keep it consistent across comparable experiments. A fixed seed controls initialization and data ordering; bitwise CUDA reproducibility across hardware/software versions is not guaranteed.

## 4. Run tests and training

Run in the repository root using your existing Python environment (no Isaac Sim launch). Dependencies: PyTorch, NumPy, PyYAML; W&B or TensorBoard for optional event logging.

```bash
python -c "import torch, numpy, yaml; print(torch.__version__, torch.cuda.is_available())"
python -c "from torch.utils.tensorboard import SummaryWriter"
python -m unittest discover -s tests -p 'test_behavior_cloning.py' -v
```

If PyYAML or TensorBoard is missing, install the missing package in the same Python environment using its package manager. If using the GCP Isaac Lab uv-managed environment, e.g. `uv pip install --python /opt/isaaclab-venv/bin/python tensorboard pyyaml`. Do not reinstall PyTorch. Use `--logger none` to train with JSON/CSV logs only. The legacy `--no-tensorboard` flag disables only TensorBoard. All run directories must be new; source data are not modified.

### A. Tiny overfit experiment

```bash
python -m humanoid_il.scripts.bc.train_bc \
    --config configs/bc/g1_mlp.yaml \
    --output outputs/bc/g1_overfit_1024 \
    --max-samples 1024 --batch-size 256 --epochs 100 \
    --validation-max-samples 4096
```

This is a wiring/optimization test, not a full validation benchmark. Four updates per epoch, 400 updates total. Inspect the fixed last-epoch policy on the same 1,024 training rows:

```bash
python -m humanoid_il.scripts.bc.evaluate_bc \
    --checkpoint outputs/bc/g1_overfit_1024/checkpoints/last.pt \
    --dataset-root datasets/processed/g1_expert_v1 \
    --split train --output outputs/bc/g1_overfit_1024/eval_train_last
```

The training error should decrease substantially and beat the training mean-action predictor. A small error is desirable but no fixed convergence threshold is established for real G1 data. If needed, extend a new run after examining loss/gradients. Do not judge tiny-set generalization by its training error. `last.pt` is used for the overfit check because `best.pt` may select an earlier epoch by validation error.

### B. Sanity experiment with full validation

```bash
python -m humanoid_il.scripts.bc.train_bc \
    --config configs/bc/g1_mlp.yaml \
    --output outputs/bc/g1_bc_102400 \
    --max-samples 102400 --epochs 20
```

25 updates/epoch at batch size 4096. Compare validation metrics against the zero and training-mean baselines. If useful, increase epochs in a new run based on convergence; 20 epochs is an initial budget, not a guarantee of convergence.

### C. Scaling experiments

Use new run directories and `--max-samples 512000`, `1024000`, `2048000`, then omit `--max-samples` for the full 4,095,988 rows. The full training set has 1,000 updates per epoch with a final batch of 4,084. Strict comparisons should control the normalization scope, number of optimizer updates/compute budget, seeds and validation protocol; same epochs imply different numbers of optimizer updates. Random mmap I/O may be the bottleneck. Benchmark epoch throughput before increasing workers or committing to all 20 epochs. Use `--num-workers` to change loader parallelism.

## 5. Metrics and interpretation

For errors $e_{ij}=\hat a_{ij}-a^E_{ij}$, MSE is the sum of squared errors divided by the number of scalar predictions. RMSE is its square root, not the mean of per-batch RMSE. MAE is the mean absolute error. Each joint gets its own MSE/RMSE/MAE/max absolute error. Accumulate sums across batches and divide by actual sample count, so a partial final batch is not overweighted.

Constant baselines use zero action and the joint-wise mean action fitted on the **exact selected training rows**, independent of the normalizer scope:

$$
\bar a_j^{\mathrm{train}}=\frac{1}{N_{\mathrm{train}}}\sum_i a^E_{ij},\qquad
S_{\mathrm{mean}}=1-\frac{\mathrm{MSE}_{\mathrm{student}}}{\mathrm{MSE}_{\mathrm{train\ mean}}}.
$$

Positive skill means improvement over the training-mean predictor; zero means equal error; negative means worse. This is a baseline-relative skill score, not necessarily the conventional test-set $R^2$ (which uses the test-set mean). A zero baseline denominator makes the score undefined (`null`). No holdout mean is fitted. The earlier smoke test's batch mean MSE of 1.7988 is only descriptive, not the formal validation baseline.

Training logs `train_online` aggregate predictions **before each minibatch update** across a changing model. They are not the error of one fixed epoch-end model. Validation evaluates the fixed epoch-end model; a separate training-split evaluation measures the exact fitted subset for a frozen checkpoint. Initial validation at epoch 0 provides a comparison but is not eligible for the best trained checkpoint.

Monitor validation MSE and skill, train/validation gap, per-joint RMSE, maximum errors, gradient norm, clipped-batch fraction and throughput. A high clipped-batch fraction can motivate reviewing the loss, learning rate and outliers but is not automatically a failure. A lower offline error is not proof of stable humanoid locomotion: the student may encounter states outside the expert occupancy distribution in closed loop. Compare command tracking, falls, reward, contacts and latency in subsequent simulator tests. DAgger will address distribution shift later.

## 6. Logs and checkpoints

```text
outputs/bc/<run>/
├── run.json
├── initial_validation.json
├── history.jsonl
├── best_validation.json
├── best_validation_joints.csv
├── summary.json
├── tensorboard/                # if enabled
├── wandb/                      # if enabled
└── checkpoints/
    ├── best.pt
    └── last.pt
```

`run.json` contains resolved configuration, provenance, counts and software/device information. `history.jsonl` contains complete per-epoch metrics; `summary.json` is written only after successful completion. `best.pt` and `last.pt` are atomically replaced after completed epochs and include architecture, model parameters, normalizer buffers, optimizer state, training mean action, config and data identity. `best.pt` is selected by lowest validation MSE for the validation subset used in that run. `last.pt` preserves the most recent epoch. These are training checkpoints, not standalone TorchScript/ONNX actors. The loader uses `torch.load(..., weights_only=True)`. Exact resume, LR scheduling, mixed precision and deployment export are not implemented in this initial patch.

### Select experiment tracking

The `logging` section in `configs/bc/g1_mlp.yaml` selects `wandb`, `tensorboard`, `both`, or `none`. W&B uses the authenticated entity when `entity: null`; set the entity explicitly if necessary. Ensure the project is private in the W&B dashboard before running online experiments. Authentication is handled by `wandb login`, not YAML or source code.

```yaml
logging:
  backend: wandb
  project: HumanoidIL
  entity: null
  group: g1_behavior_cloning
  mode: online
  log_interval: 10
```

CLI overrides: `--logger tensorboard`, `--logger both`, `--logger none`, or `--wandb-mode offline`. The legacy YAML `tensorboard: true/false` works if the new `logging` section is absent. Do not set both configuration formats.

Install W&B if necessary with `uv pip install --python /opt/isaaclab-venv/bin/python wandb`, activate the environment, then run `wandb login`. Use a new output directory for each run. The run name is the output directory basename. The W&B run ID and URL are recorded in `run.json`. W&B normally records system metrics and run metadata; source-code and Git capture are disabled, and the patch does not upload checkpoints or demonstration arrays. Do not include secrets in commands/configs; check project visibility and the service's data settings.

The logger uses separate axes for `step/*` (optimizer `global_step`) and epoch metrics (`epoch`). It logs step metrics on step 1 and every `log_interval` steps, while epoch metrics include validation, joint RMSE, throughput and gradient statistics. Initial validation is epoch 0. Local checkpoints and JSON/CSV files remain the primary durable experiment record. Logging errors are not silently swallowed: an initialization or logging failure can stop training. Use offline mode or `--logger none` if network access is unreliable. Offline W&B runs may be synced later using `wandb sync <offline-run-directory>`.

### TensorBoard alternative

Launch TensorBoard inside the training environment:

```bash
tensorboard --logdir outputs/bc --host 127.0.0.1 --port 6006
```

If this runs in Docker, make sure the port is accessible from the GCP host (e.g. an existing host-network container or an appropriate port mapping and bind address). Then forward the host port via SSH from your laptop, for example:

```bash
gcloud compute ssh techrobotic_update@isaacsim595 --zone asia-east1-c -- -N -L 6006:127.0.0.1:6006
```

Open `http://localhost:6006`. Do not expose TensorBoard publicly. The JSON/CSV files remain usable without either tracking backend.

## 7. Offline evaluation

```bash
python -m humanoid_il.scripts.bc.evaluate_bc \
    --checkpoint outputs/bc/g1_bc_102400/checkpoints/best.pt \
    --dataset-root datasets/processed/g1_expert_v1 \
    --split validation --output outputs/bc/g1_bc_102400/eval_validation
```

This evaluates all 512,000 validation rows (even if training used a smaller validation subset). Evaluation does not refit normalization or mean actions. The script writes `metrics.json` and `joint_metrics.csv` and prints the largest joint RMSE values. Use `--split test` only for the finalized experiment, not to select hyperparameters. Test is clean; it is not an independent proof of randomized closed-loop robustness.

## 8. Tests and boundaries

Synthetic CPU tests verify sample-weighted metrics, zero baseline denominator handling, optimization and frozen normalization, exact selected-subset moments, checkpoint selection/reload, full-validation evaluation, training-subset evaluation and rejection of changed metadata. Real G1 training, CUDA throughput and live tracking still require GCP validation. No training results are claimed by the patch.

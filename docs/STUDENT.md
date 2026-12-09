# HumanoidIL — deterministic BC student

Copy `humanoid_il/models/` and `tests/test_student_policy.py` into the repository.
This patch does not modify the dataset, expert checkpoint, or simulator.

## Design

`ObservationNormalizer` reads the finalized preprocessing artifact (`mean`, `variance`, `count`). It stores the float32 mean and inverse standard deviation as persistent buffers; epsilon is incorporated into the inverse standard deviation. The model receives raw stored observations, applies `(obs - mean) * inv_std` and predicts raw expert actions. Do not normalize again in the data loader or deployment runtime. The normalizer is fixed during optimization. It does not clamp normalized observations. Near-zero variance features may magnify unusual inputs; monitor this during evaluation.

`MLPPolicy` uses ELU hidden activations and a linear output. Default widths are 1060 -> 512 -> 256 -> 128 -> 29 when constructed using G1 statistics, with 711197 trainable parameters. PyTorch's default Linear initialization is used. The policy is not trained by this patch.

### Observation contract

The G1 student receives a flattened history of 10 frames, each containing 106 stored policy features. At a policy period of 0.02 s, the oldest and newest frames are separated by 0.18 s. History is ordered oldest to newest; preserve this order during deployment. The model expects the same observation scaling, clipping, feature layout and joint mappings used during collection. The stored observation is not necessarily in physical units.

| Feature group | Python slice within a frame | Dimension |
|---|---|---:|
| Base angular velocity | `0:3` | 3 |
| Projected gravity | `3:6` | 3 |
| Locomotion command | `6:9` | 3 |
| Left hand target | `9:12` | 3 |
| Right hand target | `12:15` | 3 |
| Torso orientation command | `15:18` | 3 |
| Body height command | `18:19` | 1 |
| Relative joint positions | `19:48` | 29 |
| Relative joint velocities | `48:77` | 29 |
| Previous raw actions | `77:106` | 29 |
| **Total** | | **106** |

Observation joint ordering and action joint ordering differ. Use `observation_joint_names` for joint positions/velocities and `action_joint_names` for previous actions and predicted actions. Both are recorded in the source metadata. Do not infer a joint name from the feature index alone.

### Frozen observation normalization

For retained training observations $o_i$, the preprocessing stage computes population moments independently for each feature $j$:

$$
\mu_j=\frac{1}{N}\sum_{i=1}^{N}o_{i,j},\qquad
\sigma_j^2=\frac{1}{N}\sum_{i=1}^{N}(o_{i,j}-\mu_j)^2.
$$

The normalizer applies

$$
\hat o_j=\frac{o_j-\mu_j}{\sqrt{\sigma_j^2+\epsilon}},\qquad \epsilon=10^{-6}.
$$

`torch.rsqrt(variance + eps)` precomputes the reciprocal standard deviation, so the forward pass only subtracts and multiplies. Broadcasting applies the same feature-wise statistics to each observation in a batch. `dataset.count` is the full retained split size (4,095,988), whereas `len(dataset)` may be a smaller training subset. The statistics count check must use `dataset.count` for this shared full-training artifact.

| Property | `nn.Parameter` | Persistent registered buffer | Ordinary tensor attribute |
|---|---|---|---|
| Included in `model.parameters()` | Yes | No | No |
| Normally updated by optimizer | Yes | No | No |
| Included in `state_dict()` | Yes | Yes | No |
| Moved by `model.to(device)` | Yes | Yes | No |

The normalizer uses `register_buffer` for `mean` and `inv_std` (2,120 float32 values). These are fixed model state, not trainable weights. This keeps normalization consistent when transferring the model to CUDA or saving a checkpoint. No extra normalization should occur in `ExpertDataset` or the deployment runtime.

### Network architecture and parameter count

```text
Raw observation history [B, 1060]
    -> ObservationNormalizer
    -> Linear(1060, 512) + ELU
    -> Linear(512, 256) + ELU
    -> Linear(256, 128) + ELU
    -> Linear(128, 29)
    -> Raw predicted action [B, 29]
```

Each affine layer implements $Wx+b$, with $d_{\mathrm{out}}(d_{\mathrm{in}}+1)$ trainable parameters.

| Layer | Parameters |
|---|---:|
| 1060 -> 512 | 543,232 |
| 512 -> 256 | 131,328 |
| 256 -> 128 | 32,896 |
| 128 -> 29 | 3,741 |
| **Total** | **711,197** |

The network parameters occupy approximately 2.71 MiB in FP32, excluding buffers, activations, gradients and optimizer state. Hidden widths are configurable; this is a baseline, not a claim of optimal capacity.

### Why ELU and a linear output?

ELU (exponential linear unit) is commonly used in locomotion policy architectures.

$$
\operatorname{ELU}(x)=
\begin{cases}
x, & x>0\\
\alpha(e^x-1), & x\leq0
\end{cases}
$$

The default value of $\alpha$ in PyTorch is 1. For this value, ELU is differentiable at zero, and

$$
\operatorname{ELU}'(x)=
\begin{cases}
1, & x>0\\
e^x, & x\leq0.
\end{cases}
$$

Unlike ReLU, ELU permits negative activations and retains nonzero mathematical gradients for finite negative inputs. This can reduce inactive units, but very negative inputs still produce small gradients (and numerical underflow is possible). ELU is an architectural choice, not a guarantee of better learning or locomotion stability.

The output layer is deliberately linear, without `Tanh` or `Sigmoid`. Unscaled `Tanh` bounds outputs to (-1, 1); `Sigmoid` bounds them to (0, 1). The retained expert actions are signed and extend beyond these ranges: maximum absolute values are 13.982 (train), 13.168 (validation) and 11.477 (test), as reported by the preprocessing audit. Applying either activation directly would restrict the representable expert labels. A suitably scaled bounded output is possible, but is not part of this baseline.

The policy predicts raw action coordinates, not physical joint angles or torques. The environment applies its existing action delay, clipping and scaling. For the collected G1 task, the position-target mapping uses a scale of 0.25 and clipping bound of 100, conceptually $q_{\mathrm{target}}=q_{\mathrm{default}}+0.25\,\operatorname{clip}(a_{\mathrm{delayed}},-100,100)$ in the correct joint order. The simulator-side control interface and actuator limits remain separate from the neural network. A linear output alone does not ensure safe closed-loop behaviour.

### Learning objective (next phase)

Behaviour cloning fits the deterministic policy using expert labels:

$$
\mathcal L_{\mathrm{BC}}(\theta)=\frac{1}{B d_a}\sum_{i=1}^{B}\sum_{j=1}^{d_a}(\pi_\theta(o_i)_j-a^E_{i,j})^2,\qquad d_a=29.
$$

The MSE is in squared raw action units; RMSE is in raw action units. Start with unweighted MSE and monitor joint-wise errors, since high-variance action channels can dominate the aggregate loss. The training loop, optimizer and evaluation are not implemented by this model patch. Low offline MSE does not guarantee stability under the student's own state distribution; closed-loop evaluation and potentially DAgger are needed later.

## Tests

Run from repository root using your existing Python environment:

```bash
python -m unittest discover -s tests -p 'test_student_policy.py' -v
```

## Real-data smoke test

```bash
python - <<'PY'
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from humanoid_il.dataset.expert_dataset import ExpertDataset
from humanoid_il.models import ObservationNormalizer, MLPPolicy

root = Path('datasets/processed/g1_expert_v1')
dataset = ExpertDataset(root / 'train', max_samples=102400, seed=42)
norm = ObservationNormalizer.from_npz(root / 'normalization.npz', expected_dim=dataset.obs_dim, expected_count=dataset.count)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(42)
model = MLPPolicy(norm, action_dim=dataset.action_dim).to(device).eval()
obs, target = next(iter(DataLoader(dataset, batch_size=4096, shuffle=True, num_workers=0)))
obs, target = obs.to(device), target.to(device)
with torch.no_grad():
    normalized = model.normalizer(obs)
    prediction = model(obs)
    assert torch.isfinite(normalized).all() and torch.isfinite(prediction).all()
    assert prediction.shape == target.shape
    assert torch.isfinite(target).all()
    print('Device:', device)
    print('Observation:', obs.shape)
    print('Normalized observation:', normalized.shape)
    print('Prediction:', prediction.shape)
    print('Target:', target.shape)
    print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))
    print('Max |normalized observation|:', normalized.abs().max().item())
    print('Initial MSE:', torch.nn.functional.mse_loss(prediction, target).item())

    # Distribution diagnostics (not part of the model forward pass).
    magnitude = normalized.abs()
    print("\nNormalization diagnostics")
    print("Mean:", normalized.mean().item())
    print("Std:", normalized.std(unbiased=False).item())
    for threshold in [3, 5, 10, 15]:
        count = (magnitude > threshold).sum().item()
        percentage = 100 * count / magnitude.numel()
        print(f"|z| > {threshold:2d}: {count:8d} ({percentage:.6f}%)")

    # Locate the most extreme feature in the current batch.
    row, feature = divmod(magnitude.argmax().item(), magnitude.shape[1])
    history_length = 10
    frame_dim = dataset.obs_dim // history_length
    assert dataset.obs_dim == history_length * frame_dim == 1060
    frame, offset = divmod(feature, frame_dim)
    print("\nExtreme feature diagnostics")
    print("Batch row:", row)
    print("Feature index:", feature)
    print("History frame:", frame)
    print("Within-frame index:", offset)
    print("Raw value:", obs[row, feature].item())
    print("Normalized value:", normalized[row, feature].item())
    print("Training mean:", model.normalizer.mean[feature].item())
    print("Effective std:", model.normalizer.inv_std[feature].reciprocal().item())

    # Resolve the feature group and joint name from the data contract.
    source = dataset.metadata["source_metadata"]
    groups = [(0, 3, "Base angular velocity"), (3, 6, "Projected gravity"),
              (6, 9, "Locomotion command"), (9, 12, "Left hand target"),
              (12, 15, "Right hand target"), (15, 18, "Torso orientation"),
              (18, 19, "Body height"), (19, 48, "Relative joint position"),
              (48, 77, "Relative joint velocity"), (77, 106, "Previous action")]
    for start, end, name in groups:
        if start <= offset < end:
            print("Feature group:", name)
            print("Component index:", offset - start)
            if 19 <= offset < 77:
                print("Joint:", source["observation_joint_names"][offset - start])
            elif offset >= 77:
                print("Joint:", source["action_joint_names"][offset - start])
            break

    # Constant-predictor baselines for this smoke-test batch only.
    print("\nZero predictor MSE:", target.square().mean().item())
    mean_action = target.mean(dim=0)
    print("Batch mean predictor MSE:", (target - mean_action).square().mean().item())
PY
```

A finite initial MSE checks wiring, not imitation accuracy. A random minibatch does not need to have exactly zero feature means or unit variance. The full training statistics are intentionally fixed for initial development; if conducting strict data-budget ablations, fit normalization only on each training subset and record that choice, or explicitly disclose use of shared full-training statistics. Never fit normalization on validation or test. Shape/count checks do not authenticate normalization provenance by themselves; use the artifact from the same processed root.

### Interpreting the smoke test

The initial GCP smoke test reported:

| Metric | Observed result |
|---|---|
| Device | `cuda:0` |
| Observation and normalized observation | `[4096, 1060]` |
| Prediction and target | `[4096, 29]` |
| Trainable parameters | 711,197 |
| Maximum absolute normalized observation | 15.06198 |
| Initial MSE | 4.83548 |
| Initial RMSE | Approximately 2.199 |

The maximum is calculated over 4,341,760 feature values. An absolute normalized value of 15.06 indicates an unusually large deviation from a training feature mean relative to its effective standard deviation, not necessarily corrupted data. Contact transitions, disturbances, reset states and low-variance features can produce such values. Gaussian tail probabilities should not be assumed for robot observations.

The threshold counts measure the fraction of scalar feature values exceeding each threshold, not the fraction of transitions. The printed global mean and standard deviation are pooled across the batch and all features, not feature-wise guarantees. The row index is local to the shuffled minibatch, not a canonical dataset row. For exact trajectory tracing, use source indices and the processed `episode_id.npy`, `episode_step.npy` and `source_row.npy` arrays; a shuffled batch position alone cannot recover its source row.

For formal evaluation, compare the trained model against a zero predictor and a constant action vector fitted from training data only. The batch mean baseline above is merely a local sanity check, not an independent validation baseline.

Investigate the frequency and identity of large normalized features before introducing clipping or changing epsilon. No observation clipping or additional filtering is recommended solely on the basis of a single maximum. The expanded diagnostics have not yet been run on GCP; the values above are from the earlier smoke test. Keep diagnostics outside model `forward()` to avoid unnecessary synchronization and logging during training or deployment.

## Export

Persistent buffers are included in `state_dict`. Recreate the same model architecture before loading checkpoints. A TorchScript save/load regression test checks inference equivalence on synthetic inputs, for compatibility with the project's existing expert/runtime interface. TorchScript is deprecated in newer PyTorch releases; ONNX/export integration will be addressed after training. No trained checkpoint is generated here.

## Suggested commits

```bash
git add humanoid_il/models/normalization.py
git commit -m "feat(models): add frozen observation normalizer"
git add humanoid_il/models/mlp.py humanoid_il/models/__init__.py
git commit -m "feat(models): implement deterministic MLP student policy"
git add tests/test_student_policy.py
git commit -m "test(models): validate normalization and student inference"
```

Verified with six CPU unit tests using PyTorch 2.10.0 and synthetic inputs. The initial real-data GCP CUDA smoke test has also passed. The expanded diagnostics and sustained training throughput remain unverified. No trained policy or closed-loop performance claim is made.
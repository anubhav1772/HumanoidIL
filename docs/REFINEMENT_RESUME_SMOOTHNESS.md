# M3.3.1e/f — Refinement continuation and smoothness diagnostics

This patch extends `HumanoidIL_M3_3_1_tracking_refinement.zip`. It does not change observations, actions, physics, reward weights, network architecture, PPO objective, or motion-library contracts. Use trusted local `.pt` checkpoints only (the vendored runner loads PyTorch checkpoints with `weights_only=False`).

## Continuation contract

`--resume` restores actor/critic weights, learned log-standard-deviation, Adam moments and learning rate, and the next zero-based iteration. Refinement hyperparameters, task contract, training environment count and seed must match the source run. The projection hook is reattached to Adam without reinitializing its moments or policy noise. `--warm-start` remains the option for a fresh optimization experiment; with exploration refinement it resets log-std to the configured initial value.

Every new refined checkpoint embeds `infos['humanoidil_refinement']`, schema `humanoidil_refinement_checkpoint_v1`. It contains iteration, learning configuration, current learning rate, and (when adaptive sampling is enabled) motion names/order, horizon, sampling hyperparameters, EMA durations, reset probabilities, pending terminal counts and length sums, cumulative episode counts, and the dedicated sampler generator state. The wrapper uses the vendored runner's normal save path and atomically replaces the destination. Checkpoints are taken after the rollout statistics update and optimizer step, including when periodic video scheduling saves an extra checkpoint. The final video drain is not training and does not alter the saved optimizer/sampler statistics.

This is learning-state continuation, **not bitwise simulator continuation**: physics scene, in-progress episode state, PPO rollout buffers, observation histories, Python/NumPy/global Torch RNG and simulator RNG streams are not restored. The new scene uses fresh RSI episodes. Adaptive reset draws use the restored dedicated sampler RNG when available. The global iteration counter is retained, so periodic video assignments continue based on the completed iteration and the chosen interval. Keep the original video interval if comparing round-robin assignments.

## Migrate the original Adaptive-500 checkpoint

The previous implementation saved model/Adam/iteration in `.pt` and final sampling probabilities, duration EMA and episode counts in `sampling_final.json`. It did **not** save the sampler generator state. Migration requires explicit `--allow-legacy-sampler-resume`, the original completed run's final `model_499.pt`, `run.json`, `config.json`, `contract.json`, and `sampling_final.json` in the same directory. The run status, last iteration, adaptive flag, model filename, motion ordering/config, durations and probabilities are validated. Missing/corrupt reports fail closed. Do not use a report from a different run or earlier checkpoint. The legacy generator is initialized from the configured sampler seed; the old stream cannot be recovered. Newly saved refined checkpoints do not need this flag.

Example (inside the Isaac Lab Docker environment):

```bash
TRAIN=datasets/motion/multiskill_v1/curated_221/library_train.json
ADAPTIVE_CKPT=outputs/motion/refinement_ppo/2026-12-14_12-00-31Z_refine_adaptive/model_499.pt

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --num-envs 2048 --iterations 20 --seed 42 \
    --resume "$ADAPTIVE_CKPT" --allow-legacy-sampler-resume \
    --refine-exploration --adaptive-sampling --smoothness-diagnostics \
    --video-interval 50 --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name adaptive_resume_smoke20 --output outputs/motion/refinement_ppo --visualizer none
```

Expect first iteration 500, last iteration 519; `run.json` has `sampler_resume: legacy_final_report`, `sampler_rng_restored: false`, `noise_restored`, `sampling_initial`, and `restored_learning_rate`. No `noise_reset` should appear. Confirm `Policy/std_max <= 1`, finite smoothness metrics, sampler probabilities summing to one, and a rendered final video. Inspect `model_519.pt` for the embedded sampler state if desired.

Then set `NEXT_CKPT` to the exact new `model_519.pt` and continue with 980 additional iterations (no legacy flag):

```bash
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --num-envs 2048 --iterations 980 --seed 42 \
    --resume "$NEXT_CKPT" --refine-exploration --adaptive-sampling --smoothness-diagnostics \
    --video-interval 50 --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name adaptive_resume980 --output outputs/motion/refinement_ppo --visualizer none
```

Expected first iteration 520, last 1499 (`model_1499.pt`), `sampler_resume: checkpoint`, `sampler_rng_restored: true`. This yields 1,500 total refinement iterations (500 + 20 + 980), or 172.032M total multi-skill transitions including the original 2,000 iterations. All runs have new output directories; no previous models are overwritten. Both continuations preserve the existing learning hyperparameters.

## Smoothness diagnostics

Enable with `--smoothness-diagnostics` in train, eval or PD modes. All measurements are at the policy timestep `dt = 0.02 s`, not physics-substep resolution. Let `r` be the executed **clipped normalized residual action**, `q_cmd` the post-joint-limit commanded position, `q_ref` the reference position and `dq` the actual physical joint velocity. RMS below means over the 29 joint components for each transition. Reported values are the arithmetic mean of those per-transition RMS values, weighted by the number of valid samples, not a single pooled squared-error RMS.

| Metric | Definition | Units | Validity |
|---|---|---|---|
| residual_action_rate_rms | RMS((r[t]-r[t-1])/dt) | 1/s | second transition onward |
| residual_action_acceleration_rms | RMS((r[t]-2r[t-1]+r[t-2])/dt^2) | 1/s² | third transition onward |
| joint_acceleration_rms | RMS((dq[t+1]-dq[t])/dt) | rad/s² | includes first physical transition from RSI |
| reference_acceleration_rms | RMS((dq_ref[t+1]-dq_ref[t])/dt) | rad/s² | all transitions |
| joint_acceleration_error_rms | RMS(actual acceleration minus reference acceleration) | rad/s² | all transitions |
| command_velocity_error_rms | RMS(((q_cmd[t+1]-q_cmd[t])-(q_ref[t+1]-q_ref[t]))/dt) | rad/s | includes reset command as first endpoint |
| left/right_loaded_ankle_xy_speed | horizontal ankle-roll link displacement / dt | m/s | consecutive loaded endpoints within one episode |

A small opt-in hook samples the post-physics state **before automatic reset**. Previous velocities and commands are captured before physics integration. Residual history and previous foot-loading state are cleared on each partial/full reset, never mixed across motions. The ankle metric is a *proxy*, not exact foot-ground slip: net link contact force over the existing sensor history is not ground-exclusive, and the ankle link origin is not the contact point. Foot slip can be studied later with ground-specific contact points. Torque-rate and per-joint saturation diagnostics are not added in this patch; the existing global action clipping/mean saturation metrics remain.

During training, metrics are exposed as `Smoothness/overall/<metric>` and `Smoothness/<motion>/<metric>` with corresponding `_samples` tags. The extra video robot is sliced out before statistics. In deterministic balanced evaluation, `metrics.json` and `run.json` contain `smoothness.overall` and `smoothness.per_motion`, each with `mean` and `valid_samples`. Only the first episode of each robot is included. A derivative with zero valid samples has no mean entry. Evaluation uses deterministic means, so jitter in evaluation is not direct stochastic action noise.

Example baseline evaluation (no need for exploration/adaptive flags):

```bash
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest "$TRAIN" --checkpoint "$ADAPTIVE_CKPT" \
    --episodes-per-motion 32 --seed 42 --smoothness-diagnostics \
    --output outputs/motion/refine_adaptive_eval500_smoothness --visualizer none
```

Repeat for PPO-2000, Uniform-500 and Adaptive-1500 with unique output directories. Compare per-motion completion, tracking errors, acceleration error and command velocity error; aggregate means are affected by survival bias. The diagnostics do not impose any smoothness reward or automatically choose a model.

## Tests

```bash
python -m unittest discover -s tests -p test_refinement_resume_smoothness.py -v
python -m unittest discover -s tests -p 'test_tracking*.py' -v
python -m unittest discover -s tests -p 'test_multi*.py' -v
python -m unittest discover -s tests -p test_motion_library.py -v
```

The new CPU tests cover sampler/Adam/noise/RNG round-trip, old final report migration, strict config/state validation, derivative units and masks, pre-reset terminal state capture and partial resets, video robot slicing, and balanced evaluation excluding subsequent episodes. Real CUDA/Isaac Sim integration must still be checked using the smoke continuation.

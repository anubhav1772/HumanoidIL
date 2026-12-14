# M3.3.1 — Multi-skill tracking refinement

> **Continuation update (M3.3.1e/f):** See [REFINEMENT_RESUME_SMOOTHNESS.md](REFINEMENT_RESUME_SMOOTHNESS.md) for refined checkpoint resumption, migration of older final checkpoints, and opt-in smoothness diagnostics. The experiment commands below start fresh refinement experiments.

This optional extension preserves the baseline observation (214), residual action (29),
reward, termination, reference-library, checkpoint architecture and video interfaces.
It addresses unequal transition occupancy and growing exploration variance observed
in uniform-sampling PPO-2000. It is not a claim of improved performance until evaluated.

## Adaptive reset sampling

With reset probabilities `p_m` and expected episode lengths `T_m`, the long-run
transition share is approximately proportional to `p_m * T_m`. To compensate,
maintain an EMA of terminal episode lengths per motion. At each rollout boundary,
update only motions with at least one terminal episode, using their mean episode
length (both completion and failure). Initialize all EMAs to the horizon H.

```
T_ema[m] = (1-alpha)*T_ema[m] + alpha*mean_terminal_length[m]
w[m] = (H/max(T_ema[m], min_duration))**exponent
p[m] = (1-beta)/M + beta*w[m]/sum(w)
```

Defaults: alpha=.05, beta=.5, exponent=1, min_duration=25. This yields a
6.25% minimum reset share with eight motions. Probabilities affect subsequent
implicit training resets only; starts remain uniform within the selected clip.
The sampler has a dedicated generator. Explicit RSI assignments and the extra video
robot bypass adaptive sampling. Initial construction uses the old uniform reset.
EMA changes occur once per logged PPO rollout, never within an optimizer update.
This is not guaranteed to equalize transitions; durations depend on the policy.

## Exploration

`--refine-exploration` changes the PPO algorithm configuration (entropy .0005,
initial LR 1e-4, adaptive KL unchanged). Warm-start loads actor/critic weights and
then overwrites all 29 log-standard-deviation parameters to log(.5). A fresh Adam
optimizer is used. A PyTorch optimizer post-step hook projects log_std to
[log(.05), log(1.0)] after each minibatch update. Policy architecture/config is
unchanged for checkpoint evaluation; log_std bounds are recorded separately in
config.json. This is still the existing Gaussian with a tanh mean and clipped
executed residuals, not a squashed-Gaussian policy. Adaptive KL can change LR after
initialization. The bounds are optimization constraints, not a noise annealing schedule.

## Diagnostics

`--training-diagnostics` is automatically enabled by either refinement flag.
PPO-only metrics (after slicing out the video robot):

- `Sampling/<motion>/probability`, `episode_length_ema` (adaptive only),
  `episodes_observed` (adaptive only), `mean_terminal_length` (if terminal samples),
  `transition_fraction`.
- `Policy/action_clip_fraction`: fraction of raw scalar sampled actions with |a|>1.
- `Policy/deterministic_saturation_fraction`: fraction of rollout policy means with
  |mu|>=.99; uses the actual stochastic-rollout observations, not a separate evaluation.
- `Policy/std_min`, `std_max`, `std_mean`: actual post-update log_std parameters.
- `Termination/root_height`, `root_position`, `root_orientation`: counts of failure
  conditions; can overlap. `*_fraction_of_failures` denominators exclude completions.
  Height is captured before auto-reset; position/orientation use pre-reset error metrics.

No reward is changed. These diagnostics do not quantify hard joint-position-target
clipping, foot slip or actuator saturation. The existing physical rollouts still apply.
`sampling_final.json` stores final probabilities and EMA summaries. New refined checkpoints additionally embed the sampler learning state; see the continuation update above.

## Run from the Isaac Lab container

Use the established `python` wrapper and direct trainer; avoid the nested `--` launcher.

```bash
TRAIN=datasets/motion/multiskill_v1/curated_221/library_train.json
CKPT=outputs/motion/multiskill_ppo/2026-12-14_10-43-00Z_multiskill_resume1000/model_1999.pt
python -m unittest discover -s tests -p test_tracking_refinement.py -v

# Smoke: adaptive + noise refinement, eight video evaluation events
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --warm-start "$CKPT" \
    --num-envs 64 --iterations 80 --seed 42 \
    --refine-exploration --adaptive-sampling --video-interval 10 \
    --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name refine_smoke --output outputs/motion/refinement_ppo --visualizer none

# A: exploration refinement only; uniform resets
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --warm-start "$CKPT" \
    --num-envs 2048 --iterations 500 --seed 42 \
    --refine-exploration --video-interval 50 \
    --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name refine_uniform --output outputs/motion/refinement_ppo --visualizer none

# B: identical initialization and budget; add adaptive resets
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest "$TRAIN" --warm-start "$CKPT" \
    --num-envs 2048 --iterations 500 --seed 42 \
    --refine-exploration --adaptive-sampling --video-interval 50 \
    --logger wandb --wandb-project HumanoidIL-TrackingRefinement \
    --run-name refine_adaptive --output outputs/motion/refinement_ppo --visualizer none
```

Both experiments use 24,576,000 additional training transitions and produce
model_499.pt in their respective timestamped run directories. Evaluate each with
`--mode eval --manifest "$TRAIN" --checkpoint <actual_checkpoint> --episodes-per-motion 32 --seed 42`
and a fresh output directory, using the same deterministic evaluation as the baselines.
Compare completion, mean steps, tracking error on identical motions and physical videos.
A vs B measures the additional effect of adaptive reset sampling under the same
refinement settings (one seed is exploratory, not a robust causal result). To isolate
exploration changes from more training, add a matched uniform unchanged 500-iteration
control from the same PPO-2000 weights with a fresh optimizer; this is optional.

## Checkpoint handling and limitations

Use `--warm-start` for a new refinement experiment with fresh Adam and reset noise/sampler state.
The continuation update supports `--resume` for unchanged refinement hyperparameters, restoring learned noise, optimizer and sampler state (legacy final report migration is explicit).
Physics and global RNG state are not restored; see [REFINEMENT_RESUME_SMOOTHNESS.md](REFINEMENT_RESUME_SMOOTHNESS.md).
Ordinary baseline resume and deterministic evaluation remain supported.
Use the same source reference manifest and trusted local checkpoints. No data or
weights are included in this code patch. CPU tests use synthetic tensors and mocked
simulator interfaces; actual CUDA/Isaac integration is not verified by them.

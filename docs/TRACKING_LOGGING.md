# M3.1 — Training logging

The single-motion tracking entry point supports `--logger tensorboard` (default) and
`--logger wandb`. W&B uses the existing vendored RSL-RL writer, which also writes local
TensorBoard events. A dictionary adapter exposes `to_dict()` for its configuration logger.
No control, reward, observation, PPO hyperparameter or checkpoint contract changes are made.
`--logger wandb` is for training; smoke/PD/evaluation keep their existing local reports.

## Verify inside Isaac Lab Docker

```bash
python -m unittest discover -s tests -p 'test_*tracking*.py' -v
python -c 'import wandb; print(wandb.__version__)'
```

If W&B is not installed, install it into the same Isaac Lab Python environment (not the
GMR host venv), using that environment's package manager. For example, where pip is
available: `/opt/isaaclab-venv/bin/python -m pip install wandb`.
Authenticate with `/opt/isaaclab-venv/bin/python -m wandb login` if supported, or use the
`wandb login` executable in that virtual environment. Do not put API keys in commands,
Git, or configuration files. The existing writer reads `WANDB_USERNAME` for an optional
entity; otherwise W&B uses its configured default. Use `WANDB_MODE=offline` for a local
logging test without uploading data. Online logging sends run configuration and scalar
metrics to the selected W&B project; checkpoints remain local (the runner's model upload
is disabled). The runner may also save Git code-state diffs via its existing logger.

## Two-iteration logging smoke test

After the physical smoke and PD baseline pass:

```bash
python -u -m humanoid_il.scripts.motion.train_tracking \
    --mode train --motion datasets/motion/retargeted/g1_walk1_subject2 \
    --start-frame 0 --end-frame 950 --episode-steps 200 \
    --num-envs 32 --iterations 2 --seed 42 \
    --logger wandb --wandb-project HumanoidIL-MotionTracking \
    --output outputs/motion/tracking_wandb_smoke --visualizer none
```

Verify the two learning iterations, local checkpoints, completed run.json and W&B metrics.
Training automatically creates a new timestamped child under `--output`. Training calls the existing runner and then closes
its TensorBoard writer and finalizes the W&B run even if learning raises an exception.

## Scaling the rollout

Start with 2048 environments on the L4 after the small integration test. With 24 rollout
steps and four minibatches this yields 49,152 transitions per iteration and 12,288 per
minibatch (24,576,000 total transitions for 500 iterations). Test a short 2048-env run
before committing the full budget. Monitor memory using `nvidia-smi -l 2` and compare
`Perf/total_fps`, `Perf/collection time`, `Perf/learning_time` and tracking error metrics.
Keep headroom for peak allocations during PPO updates; if memory is tight, use 1024.
4096 is an optional throughput experiment, not a requirement. Compare at the same total
transition budget and account for the change in minibatch size and update frequency.

```bash
python -u -m humanoid_il.scripts.motion.train_tracking \
    --mode train --motion datasets/motion/retargeted/g1_walk1_subject2 \
    --start-frame 0 --end-frame 950 --episode-steps 200 \
    --num-envs 2048 --iterations 500 --seed 42 \
    --logger wandb --wandb-project HumanoidIL-MotionTracking \
    --output outputs/motion/tracking_ppo --visualizer none
```

Do not infer learning success from reward alone: evaluate completion rate and tracking
errors against the zero-residual PD baseline using the same reference start states.

## Training run directories

In train mode, `--output` is a parent directory. Each run reserves a new child such as
`2026-12-13_14-00-00Z_env2048_seed42` (UTC). Existing files are untouched. If a name
already exists, `_01`, `_02`, etc. are appended. Optional `--run-name residual_v1`
replaces the default `env2048_seed42` suffix; include environment count and seed in
custom names if desired. W&B uses the resulting child directory name as its run name.
The actual path is printed before Isaac Sim launches and recorded in the run config.

Use `--exact-output` in train mode to retain the old behavior (a fresh exact path).
Smoke, PD and eval modes still require a fresh exact `--output` directory and do not
accept `--run-name`. For evaluation, pass the checkpoint from the selected training
child directory, with its adjacent `contract.json`. This is experiment isolation,
not checkpoint resumption.

# M3.1 — Single-reference whole-body RL tracking

This is a new task, separate from the M1 velocity-command locomotion task. It uses the existing G1 USD, implicit PD actuator gains/limits, M2 `reference.npz` and `skeletons.npz`, and the repository's vendored RSL-RL PPO runner. No existing files are changed. This is a simulation teacher with privileged root-state information; it is not a deployable proprioceptive policy. Multi-clip learning, domain randomization, motion correction, hardware deployment and a student are deferred. No claim of learned performance is made until training/evaluation.

## 1. Choose a reference interval

Use the same GMR model and source reference for which M2 FK was checked. `g1_walk1_subject2` was a provisional candidate based on the four-clip comparison. It had low joint speeds and relatively high candidate support, but low mean speed and ten self-collision frames. Inspect the reference video and audit before using it. Example (from the host or any environment with NumPy and the audit output):

```bash
python - <<'PY'
import numpy as np
from pathlib import Path
p = Path('outputs/motion/audit_g1_walk1_subject2/quality.npz')
with np.load(p, allow_pickle=False) as d:
    bad = np.flatnonzero(d['self_collision_depth'] > .002)
    print('Collision frames:', bad)
    print('Collision timestamps:', bad / float(d['fps']))
    print('Collision frames before 950:', bad[bad < 950])
PY
```

`--start-frame` inclusive and `--end-frame` exclusive define the training interval. The example uses `[0, 950)` as a provisional conservative crop, not a claim that every frame is clean. A K-transition episode needs K+1 states. Do not wrap a nonperiodic clip or overwrite the M2 data. If the clip is predominantly standing, choose a better stepping segment or another clip.

## 2. Execution inside Isaac Lab Docker

From the mounted HumanoidIL root (not GMR venv). Use the existing Isaac Lab Python environment and the bundled runner, not upstream RSL-RL v3.

```bash
source /opt/isaaclab-venv/bin/activate
PY=/opt/isaaclab-venv/bin/python
$PY -m unittest discover -s tests -p test_motion_tracking.py -v
```

The tested repository launcher supports `python` as a wrapper in Docker. For each run use a fresh output directory. If your setup uses the launcher explicitly, replace `$PY` with the equivalent `/workspace/isaaclab/isaaclab.sh -p` invocation.

```bash
MOTION=datasets/motion/retargeted/g1_walk1_subject2
python -m humanoid_il.scripts.motion.train_tracking --mode smoke \
    --motion "$MOTION" --start-frame 0 --end-frame 950 \
    --episode-steps 200 --num-envs 8 --smoke-steps 32 \
    --output outputs/motion/tracking_smoke --visualizer none
```

Expected: 214 actor/critic inputs, 29 actions, successful reference state initialization (RSI), finite rollout metrics. The reset checks verify root-link pose, velocity, joints and selected body origins against the stored reference. The script stops on incompatible API, model, hard joint limits or nonfinite state. `run.json` records the stage and exception. Early falls with zero residual are informative, not necessarily a software failure. The headless stage does not include rendering.

Then compare a zero-residual PD controller on the deterministic stratified start set:

```bash
python -m humanoid_il.scripts.motion.train_tracking --mode pd \
    --motion "$MOTION" --start-frame 0 --end-frame 950 \
    --episode-steps 200 --num-envs 64 --seed 42 \
    --output outputs/motion/tracking_pd --visualizer none
```

Do a tiny PPO integration test before a longer run:

```bash
python -m humanoid_il.scripts.motion.train_tracking --mode train \
    --motion "$MOTION" --start-frame 0 --end-frame 950 \
    --episode-steps 200 --num-envs 32 --iterations 2 \
    --output outputs/motion/tracking_ppo_smoke --visualizer none
```

Only after these work, start with 1024 envs, 500 iterations (12.288M policy transitions, four physics substeps each). Adjust parallelism after measuring GPU memory and throughput. These settings are a baseline, not tuned hyperparameters or a guarantee of convergence.

```bash
python -m humanoid_il.scripts.motion.train_tracking --mode train \
    --motion "$MOTION" --start-frame 0 --end-frame 950 \
    --episode-steps 200 --num-envs 1024 --iterations 500 --seed 42 \
    --output outputs/motion/tracking_ppo --visualizer none
```

TensorBoard logs/checkpoints are in the output directory. Install `tensorboard` in the Isaac venv if missing. The checkpoint's sibling `contract.json` must remain with it. Use only trusted local checkpoints because the bundled runner uses PyTorch pickle-based checkpoint loading. No resume support in this initial CLI.

```bash
ls outputs/motion/tracking_ppo/model_*.pt
# Set the path to an actual saved checkpoint, then:
CKPT=outputs/motion/tracking_ppo/model_499.pt
python -m humanoid_il.scripts.motion.train_tracking --mode eval \
    --motion "$MOTION" --start-frame 0 --end-frame 950 \
    --episode-steps 200 --num-envs 64 --seed 42 --checkpoint "$CKPT" \
    --output outputs/motion/tracking_eval --visualizer none
```

Use matching frame window, horizon and action scale; contract verifies reference/skeleton hashes and ordering. Eval defaults to deterministic stratified starts matching PD. These starts lie in the training interval: this tests tracking competence, not generalization. Repeat across seeds or hold out clips later. Do not treat results from early failures and different survival durations as directly comparable without reporting completion.

## 3. Dynamics and actions

For the G1, q has 36 coordinates (3 translation, 4 quaternion, 29 hinges); generalized velocity v has 35. The floating base has no direct actuator. Dynamics are `M(q) v_dot + h(q,v) = S^T tau + J_c(q)^T lambda`. At reset only, the reference pose and velocity are written to PhysX. At every subsequent policy step the simulator integrates the equations of motion. The reference is not imposed as a state constraint.

The action is a bounded **residual** over the next reference joint position: `q_cmd = clip(q_ref[k+1] + 0.25 * clip(a,-1,1), q_min, q_max)`. The existing implicit PD actuators approximate `tau = Kp(q_cmd-q) - Kd*q_dot`, subject to simulator torque/velocity limits. Reference velocity is an observation/reward, not a nonzero actuator velocity target. This deliberately provides a strong tracking prior; a zero residual is the open-loop reference-PD baseline. It is not the same action semantics as the earlier BC/DAgger locomotion policy. The Gaussian PPO samples are clipped at the environment boundary (not a tanh-transformed density). The bundled actor uses tanh for its mean. This is a common simple baseline with possible saturation; monitor it before changing architecture. The scale is a design choice, not tuned.

## 4. Reference indexing and RSI

At 50 Hz policy rate and 200 Hz physics rate, each transition advances one reference sample and integrates four physics substeps. At reset sample a uniform valid start index for training; evaluate on evenly spaced valid indices. Start positions are translated horizontally to each environment origin; reference body positions receive the same translation. World Z, heading, velocities and orientation are unchanged. The reference start state is written directly (including world root-link velocity and joint velocities), then read back. No noise or perturbations at this stage. Different starts improve exposure to all portions of the motion. The episode horizon is finite and remaining time is observed; completion is a natural terminal, not a time-limit truncation for a continuing task. Do not enable RSL-RL independent episode-length randomization. The script scores the post-physics state against frame k+1 before reset.

## 5. Observations and coordinate frames

Actor and critic receive the same 214-dimensional simulation state/target vector. Fields in order:

| Field | Dim |
|---|---:|
| Projected gravity in actual pelvis frame | 3 |
| Root-link linear / angular velocity in pelvis frame | 6 |
| Actual joint positions / velocities | 58 |
| Previous clipped residual action | 29 |
| Current reference joint error | 29 |
| Next reference joint positions / velocities | 58 |
| Next target root displacement in actual pelvis frame | 3 |
| First two target rotation axes in actual pelvis frame | 6 |
| Next target root linear / angular velocity in actual pelvis frame | 6 |
| Next reference body positions (5 bodies in reference pelvis frame) | 15 |
| Remaining horizon fraction | 1 |

Angular velocities are scaled by .25 and joint velocities by .1; empirical normalization disabled in this baseline. Use root **link** linear velocity, not root COM velocity, because M2 differentiates the root-link position. M2 quaternions are wxyz; Isaac Lab 3.0 uses xyzw, detected from the initial identity pose using the existing M2 helper. Internal math uses wxyz. Root orientation error is `2 acos(clamp(abs(q dot q_ref),0,1))`, invariant to sign. Body positions are transformed to each pose's own pelvis frame, separating local limb imitation from global root tracking. Track torso, ankle-roll links and wrist-roll links. This is a five-link position objective, not a complete per-link pose tracking objective.

## 6. Rewards and terminations

`r = sum_i w_i exp(-e_i / sigma_i^2) - .05 mean((a-a_prev)^2) - .02 mean(a^2) - 2*failure`. Each e_i is a squared error (joint errors averaged across joints, vector errors summed, body position errors averaged across five body origins). Reward is per policy transition, without dt scaling. The seven weights/scales:

| Error | Weight | Scale |
|---|---:|---:|
| Joint position | 1.5 | .35 rad |
| Joint velocity | .3 | 4 rad/s |
| Root-link position | .8 | .25 m |
| Root orientation | .8 | .5 rad |
| Root-link linear velocity | .5 | .6 m/s |
| Root angular velocity | .3 | 2 rad/s |
| Pelvis-relative body position | 1.5 | .15 m |

A perfect zero-residual nonterminal step earns 5.7. The goal is not a fixed speed: we track a changing reference state. Terminate when root height relative to ground <.40 m, root position error >.65 m, or root orientation error >1.2 rad. These are provisional failure criteria for ordinary walking. At a 200-step horizon an episode completes if no failure occurred. No contact-schedule matching penalty yet: M2 candidate support is not a reliable ground-truth label. Foot force indicators use max norm of net force history >5 N (includes any contacts on foot links, not exclusively ground contacts or normal force). They are logged for analysis only. Add filtered ground-force/slip rewards after a working physical baseline, rather than biasing training toward noisy reference contact labels. No explicit collision penalty at this stage; native physics collisions enabled by G1 config. Joint commands clamped to hard limits; no claim of dynamic safety.

## 7. Evaluation and acceptance

`run.json`, `contract.json`, `config.json` capture run status and config. PD/eval additionally produce `metrics.json`, `episodes.json`, `rollout.csv`. Each eval counts one first episode per env, even if the environment auto-resets; later transitions excluded from metrics. `completed`, `failed`, `incomplete` report counts; `mean_steps` measures survival. Error metrics are means of per-step magnitudes (joint magnitudes are per-joint RMS; body magnitude is RMS over links), not pooled global RMSE. Compare completion, root/body/joint tracking errors and reward together; a failing policy can appear to have small average errors simply by terminating early. Foot force indicators are diagnostic, not proof of contact quality. Train metrics appear in TensorBoard `Tracking/*`; the log's completed/failed values are per-step fractions. Record a separate physical-rollout visualization and force/torque/slip diagnostics once this environment is verified. Do not equate kinematic M2 playback with physical M3 execution.

First acceptance: finite observations/actions/errors, successful RSI, physics_steps > 0, correct end-frame bounds, PPO updates and checkpoint loading. Next acceptance: evaluate PPO vs PD on the same 64 starts and demonstrate improved survival/quality. No target success rate is asserted without measurements. For future M3.2: GPU vectorized multi-clip sampling, explicit contact regularization, longer horizons, adaptive sampling and robustness. The M2 reference remains unmodified and no dataset or model assets are bundled.

## 8. Validation of this patch

CPU math unit tests and syntax compilation only. The Isaac Lab 3.0 PhysX runtime is not available in the packaging environment. The reset APIs and runner were checked against the existing repository and upstream Isaac Lab interface, but exact installed RC behavior still needs the GCP smoke test. In particular, verify native root-link velocity writes/readback, contact-sensor proxy tensors and post-reset body cache refresh. Runtime finite/RSI checks synchronize GPU operations, which is acceptable for first debugging but may reduce throughput; profile after correctness. Do not change PPO settings to mask a reset or mapping error.

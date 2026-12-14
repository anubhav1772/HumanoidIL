# M3.2.2 — Multi-motion reference-state initialization

This milestone connects the M3.2.1 packed motion library to the existing G1 tracking physics. It adds a separate `G1MultiTrackingEnv`; the validated single-motion environment, training CLI and checkpoints are unchanged. No PPO optimization is performed by the new smoke CLI. Multi-motion training, evaluation and video integration are later milestones.

## Reference assignment

Each robot stores `motion_ids`, `frame_ids` (current original frame), `start_frames` and a constant world translation `offset`. All are device-resident. The episode length is still managed by the existing tracking step.

For a selected clip with original crop `[b, e)` and horizon `H`, a reset samples a motion uniformly and then a frame uniformly from `[b, e-H-1]` (inclusive). Explicit motion/start pairs are also supported for diagnostics. The motion ID is held fixed until reset, and the frame increases by one after each physical policy step. Only the environments that terminate are reassigned. `H` transitions require `H+1` reference states.

The packed lookup index is `offsets[motion_id] + frame_id - starts[motion_id]`. Observation lookahead is clamped to the selected clip's final frame, not the final frame of the concatenated tensor. The physical step does not wrap or clamp its target: valid initialization and reset at the horizon guarantee the target is in range.

RSI initializes position, quaternion, world root-link velocities, joint positions and joint velocities. For an environment origin `o` and initial reference root `p`, the translation is `offset = o - [p_x,p_y,0]`. Apply the same translation to all reference body positions and root positions for the duration of the episode. Orientations, velocities and joint coordinates are not translated. This keeps horizontal starting position at the environment origin, while preserving the reference height relative to the origin and its subsequent global displacement. The simulator state is written only at reset; all subsequent transitions integrate physics. The original readback tolerances are retained (1 mm for root position, 0.001 rad for joint position, 0.01 in the corresponding velocity units, 2 mm for body positions, quaternion dot tolerance `1e-5`).

`G1MultiTrackingEnv` inherits `state`, physical integration, tracking reward, failure/horizon termination and `evaluate` from `G1TrackingEnv`. Its `index` property aliases `frame_ids` for compatibility with the inherited step. The scene initialization and RSI write sequence use the same Isaac Lab 3.0 APIs. The observation/action contract stays 214/29, physics dt 0.005 s, decimation 4, policy dt 0.02 s. All clips are reordered to the actual articulation joint names once and checked against its hard joint limits. No motion one-hot identifier is added to the actor.

The returned `extras['motion_ids']`, `extras['start_frames']` and `extras['frame_ids']` describe the **transition just executed**, before automatic reset. The environment's live cursor and returned observation describe the **next state**, possibly from a new motion. Use pre-reset identity for per-motion metrics.

## Installation and tests

Extract the M3.2.2 archive at the repository root after M3.2.1. It adds new files only.

```bash
python -m unittest discover -s tests -p 'test_multi_motion_state.py' -v
python -m unittest discover -s tests -p 'test_motion_library.py' -v
python -m unittest discover -s tests -p 'test_motion_tracking.py' -v
```

The new tests use the existing `test_motion_library.py` synthetic fixture. They exercise translation, observation compatibility, independent partial reset, boundary handling, invalid assignment rejection, and seeded sampling. They do not run Isaac Lab.

## Physical smoke test (GCP / Isaac Lab Docker)

Use the existing local four-motion manifest. The three full walking clips remain provisional; quality inspection/cropping is required before training. Do not commit raw/retargeted reference data.

```bash
python -u -m humanoid_il.scripts.motion.smoke_multi_tracking \
    --manifest datasets/motion/library.json \
    --num-envs 16 --episode-steps 200 --steps 220 --seed 42 \
    --output outputs/motion/multi_rsi_smoke16 \
    --visualizer none
```

The output directory must not already exist. The smoke requires at least two clips and at least one robot per clip. Initial randomized RSI is followed by a balanced explicit assignment at each clip's last legal start. One robot is then deliberately switched to another clip to verify that other robots' cursor, episode counters, residual history and physical state are unaffected. The physical rollout uses zero residual actions. At each policy step the script verifies finite observations/rewards, clip boundaries, pre-reset metadata, advancement of live robots, and valid resets of terminated robots. The report includes transition counts, failures, completions, resets and actual motion switches grouped by the old motion ID. An auto-reset may sample the same motion again, so switches can be fewer than resets.

Inspect `run.json` and `library.json` in the output directory. For 16 robots and 220 policy steps expect 3,520 transitions and 880 physics steps, `partial_reset_isolation`, `rsi_readback`, `frame_boundary_checks` marked passed, and `auto_reset_exercised: true` for a full-horizon smoke. Initial histogram should be `[4,4,4,4]` with four clips; actual random assignments after resets will vary. PD failures are expected and are not evidence of infrastructure failure. If a clip fails hard-limit or RSI checks, diagnose the clip/selected crop before changing thresholds. Repeat with 64 then 2,048 robots (fresh directories) to assess scaling. The smoke performs extra synchronous diagnostics each step, so its runtime is not a PPO throughput benchmark.

## Scope and next step

This stage does not train a policy, produce motion videos, change the existing single-motion checkpoint contract, or establish dynamic feasibility across the library. M3.2.3 will add a dedicated multi-motion training CLI, compatible warm-start loading (not a strict same-task resume), and explicit per-motion evaluation. M3.2.4 will extend periodic recording to include motion identity. Isaac Lab and GPU smoke execution must be verified on the user's installation; CPU tests alone cannot establish PhysX integration correctness.

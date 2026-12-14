# M3.2.3–4 — Multi-motion residual PPO

## Scope

Train one shared policy on a curated GPU motion library, retaining M3.1's 214 observation features, 29 residual actions, 50 Hz policy, 200 Hz physics, reward specifications and termination conditions. Uniform sampling over motions then valid starts takes place at each reset. This is multi-motion walking, not yet diverse multi-skill or unseen-motion validation. No domain randomization or trajectory repair is introduced.

The patch changes only the multi-motion environment (enables the inherited pre-reset recording hook), adds a training CLI, a training/evaluation helper and a crop selector. The single-motion CLI and video pipeline remain unchanged.

## 1. Review M2 motion quality first

Use the same GMR revision, model and MuJoCo version as the original M2 benchmark, preferably in the GMR host environment. The prior audit folders are documented in `MOTION_QUALITY_RESULTS.md`. Check `quality.json` and `quality.npz` exist for each. If missing, regenerate consistently rather than combining audit settings or versions.

```bash
cd ~/workspace/HumanoidIL
source ~/workspace/GMR/.venv/bin/activate
python -c 'import mujoco; print(mujoco.__version__)'

python -m humanoid_il.scripts.motion.select_motion_crops \
    --manifest datasets/motion/library.json \
    --audit walk1_subject2=outputs/motion/audit_g1_walk1_subject2 \
    --audit walk2_subject1=outputs/motion/audit_g1_walk2_subject1 \
    --audit walk1_subject5=outputs/motion/audit_g1_walk1_subject5 \
    --audit walk_20s=outputs/motion/audit_g1_walk1_subject1_v2 \
    --episode-steps 200 --min-frames 301 --min-support 0.5 --min-speed 0.1 \
    --output datasets/motion/library_curated.json \
    --report outputs/motion/crop_review.json
```

If those audit directories are absent, for example regenerate all four together:

```bash
for clip in g1_walk1_subject2 g1_walk2_subject1 g1_walk1_subject5 g1_walk_20s; do
    python -m humanoid_il.scripts.motion.audit_motion \
        --motion "datasets/motion/retargeted/$clip" \
        --model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
        --deployment-info deployment_info.json \
        --output "outputs/motion/audit_curated_$clip" --plot || break
done
```

In that case use the corresponding `audit_curated_g1_*` paths in all four `--audit` arguments. Do not overwrite existing audits. The selector checks reference hashes, retargeting model hashes, common MuJoCo version, original M2 thresholds and absence of reported velocity-limit violations. It does not require Isaac Lab or a GPU.

The selection is constrained to the existing manifest crop. For each candidate `[a,b)`, use `b-a` states, `b-a-1` intervals. Reject any crop with detected significant self-collision or non-foot floor collision, joint position violation, >5 mm foot penetration or reference root height below 0.4 m. Require at least 301 frames (and at least horizon+1), candidate support on at least half the intervals and mean horizontal root path speed of at least 0.1 m/s. Select longest eligible crop, tie-break by support then speed. The report includes excluded clips, proposed crops, longest unsupported interval run, foot sliding fraction and P95 slip. Thresholds are heuristic and configurable for support, minimum length and speed; no automatic loosening. Fewer than two qualifying clips produces a report and no training manifest.

```bash
cat outputs/motion/crop_review.json
cat datasets/motion/library_curated.json
```

Review the chosen segments visually and inspect slip/unsupported-duration diagnostics before training. Candidate support is geometric, not force-supported contact; model filters and discrete samples limit collision detection. The report does not certify dynamic feasibility. If a clip is excluded, first inspect or re-retarget it, rather than blindly reducing quality thresholds. The previously validated `walk1_subject2` crop can be narrowed by this screen. Keep original and curated manifests separate. Exact numerical crop results require local raw audit arrays, which are not shipped.

## 2. Inspect and smoke-test the curated manifest (inside Isaac Lab Docker)

```bash
python -m unittest discover -s tests -p 'test_multi_tracking_training.py' -v
python -m humanoid_il.scripts.motion.inspect_motion_library \
    --manifest datasets/motion/library_curated.json --episode-steps 200 \
    --sample-count 2048 --device cuda:0 --output outputs/motion/library_curated_inspection.json
python -u -m humanoid_il.scripts.motion.smoke_multi_tracking \
    --manifest datasets/motion/library_curated.json --num-envs 64 \
    --episode-steps 200 --steps 220 --seed 42 \
    --output outputs/motion/multi_curated_smoke64 --visualizer none
```

## 3. Warm-start versus resume

Use the original `model_1999.pt` from M3.1 with its adjacent `contract.json` and `config.json` (not a checkpoint copied into a directory without these files). Inspect `find outputs/motion/tracking_ppo -name model_1999.pt` and set the intended path, e.g.:

```bash
SINGLE_CKPT=$(find outputs/motion/tracking_ppo -name model_1999.pt -print -quit)
test -f "$SINGLE_CKPT" && test -f "$(dirname "$SINGLE_CKPT")/contract.json" && test -f "$(dirname "$SINGLE_CKPT")/config.json"
```

Warm-start checks the source schema, observation/control semantics, policy configuration and absence of normalization. Load the actor, critic and learned exploration parameters; the optimizer and adaptive learning rate are fresh, iteration counter starts at 0. `--resume` instead requires identical multi-motion contract (including crops, hashes, order) and PPO optimization configuration and restores optimizer, LR and iteration. Neither restores exact simulator/RNG/rollout state. Only load trusted local checkpoints. Omitting both starts from scratch.

## 4. Optional pre-training baseline on the selected motions

Use exactly 16 evenly distributed valid starting states per clip, for PD and optionally for the transferred single-motion policy. There is one first episode per robot; after terminal reset, subsequent transitions are ignored in the evaluation.

```bash
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode pd --manifest datasets/motion/library_curated.json \
    --episodes-per-motion 16 --seed 42 --output outputs/motion/multi_pd_eval --visualizer none
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest datasets/motion/library_curated.json \
    --episodes-per-motion 16 --seed 42 --checkpoint "$SINGLE_CKPT" --transfer-eval \
    --output outputs/motion/multi_transfer_eval --visualizer none
```

`--transfer-eval` explicitly permits a changed reference distribution while preserving the network/control contract. Standard evaluation requires an exact multi-motion contract. This is not an unseen-motion benchmark: one clip was used in M3.1, and all selected clips are planned for M3.2 training.

## 5. Test training and videos on a small run

```bash
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest datasets/motion/library_curated.json \
    --num-envs 32 --iterations 20 --seed 42 --warm-start "$SINGLE_CKPT" \
    --video-interval 10 --logger wandb --wandb-project HumanoidIL-MultiMotionTracking \
    --run-name multi_video_smoke --output outputs/motion/multi_tracking_ppo --visualizer none
```

Expect two videos, at completed iterations 10 and 20, for the first two manifest motions. The final checkpoint is `model_19.pt`. This checks integration, not convergence. The extra robot shares the physics scene and RNG but its observations, rewards, dones, episode stats and motion statistics are excluded from PPO. It uses a frozen deterministic actor. The actual trajectory is captured before auto-reset and rendered against the reference in a separate MuJoCo subprocess. The rendering model XML hash must match each motion's recorded model hash. If GL/rendering fails, retain the NPZ and status; if W&B upload fails, keep the local MP4. Evaluation requires some extra simulation/render overhead; exact trajectories need not match a run without videos. Check `run.json` and `videos/*/video_status.json` before scaling.

## 6. Full multi-motion training

```bash
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode train --manifest datasets/motion/library_curated.json \
    --num-envs 2048 --iterations 2000 --seed 42 --warm-start "$SINGLE_CKPT" \
    --video-interval 100 --logger wandb --wandb-project HumanoidIL-MultiMotionTracking \
    --run-name multi_walk_warmstart --output outputs/motion/multi_tracking_ppo --visualizer none
```

This gives 98,304,000 additional training transitions (2048 x 24 x 2000), excluding video-robot experience. The zero-based final checkpoint is `model_1999.pt` for this new lineage. Video selection cycles through the curated manifest, fixed valid midpoint per motion (use `--video-random-start` to vary starts). W&B records `Evaluation/video`, motion ID/name, checkpoint iteration, start frame, length and completion. One video is scheduled every 100 completed PPO iterations, plus a final evaluation if not already scheduled. A video usually finishes in subsequent rollouts, so W&B's log step need not equal the checkpoint iteration; use `Evaluation/checkpoint_iteration` for identification. The final drain does not update PPO.

Per-motion training metrics under `Motion/<name>/` are computed over each PPO rollout, using motion identity captured before auto-reset. Rewards and errors are transition-weighted. Completion rate = completed / (completed + failed) among terminal transitions in the rollout; omitted when no episode ended, not falsely set to zero. Motion transition counts need not be equal because episode durations differ. `Tracking/*` remains the global transition statistic. `Train/*` uses the original runner's recent episode buffer.

## 7. Balanced post-training evaluation

Locate the desired run explicitly (choose the intended run if multiple exist):

```bash
find outputs/motion/multi_tracking_ppo -name model_1999.pt
MULTI_CKPT=$(find outputs/motion/multi_tracking_ppo -name model_1999.pt -print -quit)
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest datasets/motion/library_curated.json \
    --episodes-per-motion 16 --seed 42 --checkpoint "$MULTI_CKPT" \
    --output outputs/motion/multi_ppo2000_eval --visualizer none
```

`metrics.json` includes total and per-motion completion rate, failures, incomplete episodes, mean duration and transition-weighted errors/reward. `episodes.json` stores individual results and original starting frame, and `library.json` maps IDs to names and provenance. All three evaluation modes use matched stratified starting frames. Tracking errors on surviving intervals differ in horizon when episodes fail early, so compare completion and mean duration together with errors. Equal episodes per motion does not imply equal transition counts. This evaluation uses the training motion distribution and is simulation-only.

## Verification and limitations

CPU regression tests cover crop selection, balanced starts, terminal motion attribution, missing episode denominators, mock warm-start, evaluation masking and video isolation/terminal recording. Existing single-motion and motion library regressions remain in place. Actual Isaac Lab PPO integration, GPU scalability, headless rendering and W&B upload require the GCP smoke run. No raw dataset arrays or trained weights are included in this patch. Keep adapted motion data and derived media local unless redistribution is permitted.

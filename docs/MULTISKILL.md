# M3.2.3b/c — Batch retargeting and multi-skill tracking

The validated two-walking-motion policy is the seed baseline (64/64 deterministic episodes, 500 additional PPO iterations). The new batch workflow reuses GMR retargeting, the M2 MuJoCo geometry audit, the M3 GPU motion library and the existing shared residual PPO trainer. It changes neither observations (214) nor actions (29), reward weights, controller, simulator nor PPO hyperparameters. No extra skill label enters the policy. The reference state in the observation conditions it on the desired movement.

## Scope and limitations

Begin with walking, running, aiming and dancing. These are dataset filename categories, not guaranteed frame-level behaviour labels; inspect exact crops. Avoid fall/recovery, obstacles, fighting and jumping until the environment, termination criteria and task-specific quality checks are adapted. Run clips may include flight phases; geometric near-ground support is not a contact-force measurement. None of the kinematic checks certifies dynamics or hardware safety. No contact correction or physical trajectory repair is performed.

The plan keeps whole BVH sources disjoint by SHA-256 before screening. Held-out clips may include the same human subjects as training; this is source-clip holdout, not subject-level generalization. Keep holdout out of training and model selection if reporting a final generalization test. If a new dataset plan is made after using another checkpoint, explicitly ensure its prior training sources remain excluded from holdout.

All references, source files, audit arrays, preview videos and plan/report metadata belong in private `datasets/` or `outputs/`. Respect LAFAN1 terms; do not commit raw or retargeted motion arrays or derived previews without appropriate permissions. GMR is an external dependency. The recorded MJCF hash does not cover external meshes; keep the original GMR checkout/assets. A source prefix of 600 frames is a bounded initial search, not exhaustive sequence curation.

## 1. Batch plan on GCP host, outside Docker

Install the additive patch with `unzip -n` from the repo root. Existing M3.2.3/4 training files and the video recording fix must already be installed. Activate the same GMR virtual environment used for M2:

```bash
cd ~/workspace/HumanoidIL
source ~/workspace/GMR/.venv/bin/activate
BATCH=datasets/motion/multiskill_v1
python -m humanoid_il.scripts.motion.batch_retarget plan \
    --raw-root datasets/motion/raw/lafan1 \
    --seed-manifest datasets/motion/library_curated.json \
    --batch-root "$BATCH" --gmr ../GMR \
    --max-source-frames 600 --seed 42
```

This scans supported filename categories (`walkN_subjectM`, `runN_subjectM`, `aimingN_subjectM`, `danceN_subjectM`), detects exact duplicate sources, preserves the two walking crops and their hashes, and creates an explicit deterministic candidate split. The default target is two training clips and one held-out clip per skill. It tries up to four new training candidates per skill and up to two held-out candidates, retaining an extra training candidate where possible. For walking, no new training candidates are scheduled if the two seed references already fill the quota. Candidate selection is deterministic from the seed and source hashes, not optimized on held-out results. If the discovered pool is too small, curation reports shortages. The plan records the GMR revision, model and deployment hashes, paths and source frame cap. Inspect `plan.json` before processing. Plan paths are absolute host paths: run processing and curation in the same host environment.

## 2. Retarget and audit

```bash
python -u -m humanoid_il.scripts.motion.batch_retarget process \
    --plan "$BATCH/plan.json" --plot
```

Each new source gets its own GMR solver process; all bundles use 50 Hz and the existing deployment joint order. The previously trained walking bundles are reused unchanged and re-audited with the same model and thresholds. Every clip gets a separate audit and log. Outputs are atomic within each existing retarget/audit utility. If interrupted, rerun the same command: completed compatible bundles/audits are reused. A provenance mismatch is an error, not permission to overwrite. Failed subprocesses are reported per clip and the command exits nonzero. Inspect `process_report.json` and `logs/`. Fix the underlying dependency or path error; do not remove successful data indiscriminately.

## 3. Curate candidate crops

```bash
python -m humanoid_il.scripts.motion.batch_retarget curate \
    --plan "$BATCH/plan.json" --output "$BATCH/curated" \
    --episode-steps 200 --min-frames 301 --clips-per-skill 2 --heldout-per-skill 1
```

Common criteria use the original M2 audit: no recorded significant self-collision or non-foot ground penetration, no joint-limit violations, no foot penetration deeper than 5 mm, root height at least 0.4 m, no reported joint velocity-limit violations anywhere in the audited clip. A velocity violation excludes the whole clip conservatively. The candidate must span at least 301 frames (6 seconds at 50 Hz), and the selected crop must have joint velocity RMS at least 0.05 rad/s. The longest qualifying contiguous crop is selected using the existing prefix-sum search; the post-selection activity test may reject a clip even if a shorter active crop exists. Seed crops must remain identical. Support/speed screening differs by category:

| Skill | Min candidate support fraction | Min mean horizontal path speed (m/s) |
|---|---:|---:|
| walk | 0.50 | 0.10 |
| run | 0.15 | 0.35 |
| aiming | 0.65 | 0.00 |
| dance | 0.30 | 0.00 |

These are provisional engineering heuristics. Aiming and dancing can be stationary horizontally; running permits flight. Long no-candidate-support intervals are reported for review, not assumed to mean airborne motion. Inspect the reported foot slip and clearance, joint activity, and actual movement. A filename is not a guarantee of running or aiming. No thresholds are relaxed automatically.

The report `curated/review.json` lists each clip's decision and reasons. Only when the requested per-skill training quota is met is `library_train.json` created. Similarly `library_heldout.json` requires its independent quota. Equal numbers of clips give equal probability of sampling each skill at **episode reset**, not equal PPO transition counts. A shortage is a reason to review and improve candidates, not to silently lower quality or mix train/test. If running is not ready, an explicit alternate first experiment is possible:

```bash
python -m humanoid_il.scripts.motion.batch_retarget curate \
    --plan "$BATCH/plan.json" --output "$BATCH/curated_no_run" \
    --skills walk aiming dance
```

If more candidates or longer source segments are needed, create a fresh batch plan, preserving already established train/held-out roles when comparing experiments. Do not use a new split to claim generalization of a checkpoint trained on a prior split. This implementation does not automatically extend an existing plan or repair references.

## 4. Preview exact selected intervals (host GMR environment)

```bash
REVIEW="$BATCH/curated/review.json"
python -m humanoid_il.scripts.motion.batch_retarget preview \
    --review "$REVIEW" --split train --output "$BATCH/previews_train"
```

Add `--name <selected_name>` to preview one clip, or `--gl osmesa` if EGL is unavailable and OSMesa is installed. This renders only the selected crop using a temporary sliced NPZ. It is a kinematic preview, not a physical rollout. Training reference arrays and indices are unchanged. Inspect these privately. `--approve` in the training launcher is a deliberate manual gate after review.

## 5. Isaac Lab inside Docker

Use the bind-mounted repo and existing Python wrapper. Paths below are relative and remain valid inside Docker; host-only absolute paths in the review are not used for training. Adjust `CURATED` if an explicit subset was selected.

```bash
CURATED=datasets/motion/multiskill_v1/curated
REVIEW="$CURATED/review.json"
TRAIN="$CURATED/library_train.json"
CKPT=outputs/motion/multi_tracking_ppo/2026-12-14_08-49-43Z_multi_walk_warmstart/model_499.pt
python -m unittest discover -s tests -p test_multiskill.py -v
python -m humanoid_il.scripts.motion.inspect_motion_library \
    --manifest "$TRAIN" --episode-steps 200 --sample-count 2048 \
    --device cuda:0 --output outputs/motion/multiskill_library_inspection.json
python -u -m humanoid_il.scripts.motion.smoke_multi_tracking \
    --manifest "$TRAIN" --num-envs 64 --episode-steps 200 --steps 220 \
    --seed 42 --output outputs/motion/multiskill_rsi_smoke64 --visualizer none
```

A failed zero-residual PD episode does not invalidate the infrastructure; inspect RSI, boundaries, motion switches and finite observations. Verify model asset availability for periodic videos. The maximum spatial span determines simulator environment spacing; check the GPU scene fits before using 2048 robots.

## 6. Baseline and PPO smoke

The new launcher validates selected manifest hash, crop bounds, reference and skeleton hashes, source identity, disjoint split and balanced skill quotas. It forwards all normal trainer options to the unchanged trainer. Train requires `--approve`. Held-out training is rejected. Evaluation on a changed library must use transfer-eval semantics. Use the validated walking checkpoint as the warm-start; this starts a new optimizer and iteration counter. Use `--resume` only for the exact same training contract.

```bash
python -u -m humanoid_il.scripts.motion.train_multiskill \
    --review "$REVIEW" --mode eval --split train -- \
    --checkpoint "$CKPT" --transfer-eval --episodes-per-motion 16 --seed 42 \
    --output outputs/motion/multiskill_transfer_eval --visualizer none
python -u -m humanoid_il.scripts.motion.train_multiskill \
    --review "$REVIEW" --mode train --approve -- \
    --num-envs 32 --iterations 20 --seed 42 --warm-start "$CKPT" \
    --video-interval 10 --logger wandb --wandb-project HumanoidIL-MultiSkillTracking \
    --run-name multiskill_smoke --output outputs/motion/multiskill_ppo --visualizer none
```

The smoke performs 15,360 PPO transitions, excluding the video robot. The existing trainer schedules two deterministic videos. The run should finish with `model_19.pt`, `videos_rendered=2`, `video_render_failures=0`. Check both local videos and W&B media uploads (render success alone is not upload verification). Optional PD baseline: use `--mode pd` and remove `--checkpoint` / `--transfer-eval` from the first command.

## 7. Full multi-skill PPO

```bash
python -u -m humanoid_il.scripts.motion.train_multiskill \
    --review "$REVIEW" --mode train --approve -- \
    --num-envs 2048 --iterations 1000 --seed 42 --warm-start "$CKPT" \
    --video-interval 100 --logger wandb --wandb-project HumanoidIL-MultiSkillTracking \
    --run-name multiskill_warmstart --output outputs/motion/multiskill_ppo --visualizer none
```

Initial proposed budget: 49,152,000 new transitions; 24 steps per rollout, 5 PPO epochs, 4 minibatches, 200-step episode horizon. With 8 clips, the first 800 iterations cover all clips in round-robin videos. Monitor per-motion `Motion/<name>/...` W&B metrics, including transitions and completion rate. No explicit adaptive sampling or separate skill ID network is introduced. Since longer-surviving motions contribute more experience, balanced reset probability need not produce balanced rollout data. Compare deterministic checkpoint performance, not just stochastic training statistics. If completion is poor, inspect difficult crops and termination errors before increasing the training budget.

## 8. Deterministic skill evaluation

Choose the checkpoint from the desired full run, with its original contract and config files. Do not use `find -print-quit` when multiple runs have the same checkpoint filename.

```bash
MULTI_CKPT=outputs/motion/multiskill_ppo/<actual_run>/model_999.pt
python -u -m humanoid_il.scripts.motion.train_multiskill \
    --review "$REVIEW" --split train --mode eval -- \
    --checkpoint "$MULTI_CKPT" --episodes-per-motion 32 --seed 42 \
    --output outputs/motion/multiskill_eval1000 --visualizer none
python -m humanoid_il.scripts.motion.train_multiskill \
    --review "$REVIEW" --split train --mode summarize \
    --evaluation-run outputs/motion/multiskill_eval1000/run.json \
    --summary-output outputs/motion/multiskill_eval1000/skills.json
```

The summary aggregates episode completion by skill and weights step metrics by actual evaluated transitions. It validates the evaluation library against the reviewed split. Training metrics remain the existing per-motion W&B logs; skill-level aggregate JSON is produced after deterministic evaluation.

Only if `library_heldout.json` exists and the source split is preserved, evaluate the final policy on held-out clips with `--split heldout --mode eval` and a separate output path. The launcher automatically applies `--transfer-eval` for held-out evaluation. Generate the matching skill summary with `--split heldout`. This does not establish real-world transfer or generalization to other subjects, tasks or environments.

## Validation

Run `python -m unittest discover -s tests -p test_multiskill.py -v` in the Isaac Python environment or a CPU environment with NumPy, SciPy and PyTorch. Tests use synthetic bundles/audits to verify deterministic disjoint splitting, quality quota gates, seed crop preservation, manifest loading, tamper detection, delegated launch and weighted skill summaries. Real GMR processing, crop previews, Isaac multi-skill training and held-out evaluation must be validated on the actual data and GPU.

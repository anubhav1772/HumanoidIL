# M3.3.2 — Held-out reference and continuous-horizon evaluation

Evaluation-only extension to the existing deterministic multi-motion evaluator. No PPO updates, reward changes, domain randomization, or changes to the actor/critic are required.

## Protocol

- Freeze the selected Adaptive-2000 checkpoint and use the original eight-clip training manifest.
- Select one unseen source BVH per skill (walking, running, aiming, dancing) using the existing geometric curation rules, **before** policy evaluation. A whole source hash is the split unit, not a temporal window. This is not a subject-disjoint test.
- Reuse the original held-out candidate bundles and audits. By default, add up to four previously unassigned walking sources, ranked deterministically with seed 42, because the original walking held-out quota was not satisfied. All original training-pool source hashes are excluded, even those not selected for training.
- Preserve the 221-frame minimum crop, 50 Hz references, original velocity/collision/penetration rules, skill-specific support/speed thresholds and joint activity threshold. No automatic relaxation or performance-based clip selection. These rules are geometric screens, not dynamics validation.
- Evaluate 32 stratified starts per held-out motion, 200 policy steps (4 s), seed 42, and deterministic actions. Report unique starts: a short crop can produce repeated starts. If fewer than four skills are available, the balanced held-out manifest is blocked unless the user explicitly requests a partial suite.
- Separately evaluate 500 consecutive policy steps (10 s) on unchanged eligible training crops and optionally eligible held-out crops. A crop must have at least 501 reference states; no concatenation, looping or resets between 4 s segments. Each robot contributes only its first episode, ending at failure or the specified horizon. A robot that terminates early may auto-reset in the simulator, but later episodes never contribute to metrics.
- The 10 s experiment is an explicit out-of-training-horizon diagnostic. The normalized remaining-time observation changes from `1 - t/200` to `1 - t/500`. It does not establish long-horizon training or indefinite tracking. Keep the original 4 s benchmark separate.

## 1. Prepare the evaluation suite on the GCP host

From the repository root, in the same GMR environment and filesystem used for the original batch:

```bash
source ../GMR/.venv/bin/activate
BATCH=datasets/motion/multiskill_v1
TRAIN="$BATCH/curated_221/library_train.json"
GEN=datasets/motion/generalization_v1

python -m humanoid_il.scripts.motion.prepare_generalization plan \
    --original-plan "$BATCH/plan.json" --train-manifest "$TRAIN" \
    --raw-root datasets/motion/raw/lafan1 --output "$GEN" \
    --seed 42 --supplement-skills walk --extra-per-skill 4

python -m humanoid_il.scripts.motion.batch_retarget process \
    --plan "$GEN/plan.json" --plot

python -m humanoid_il.scripts.motion.prepare_generalization curate \
    --plan "$GEN/plan.json" --train-manifest "$TRAIN" \
    --output "$GEN/curated" --long-steps 500
```

Review `plan.json`, `process_report.json`, and `curated/suite.json`. In the latter, `missing_skills`, `candidates` and `suites` record exclusions, exact crops, audit warnings and integrity hashes. Inspect any long no-support intervals; they do not prove flight or contact. Original paths in candidate/audit records are host paths; the actual evaluation manifests and training-manifest locator are relative and portable inside the existing mounted repository.

If no additional walking source passes the same screening, make a fresh plan root with `--extra-per-skill 20` (or supplement other missing skills explicitly). The original held-out candidates are reused. Do not overwrite existing plans or train on test motions. If accepting a smaller diagnostic, repeat curation into a fresh directory with `--allow-partial`; report missing skills and never call that a balanced four-skill benchmark. The long-training subset is available independently of held-out quota.

## 2. Evaluate in Isaac Lab Docker

Use the existing Isaac Lab Python launcher, not the host GMR interpreter. From the mounted repository root:

```bash
GEN=datasets/motion/generalization_v1
SUITE="$GEN/curated/suite.json"
CKPT=outputs/motion/refinement_ppo/2026-12-14_15-06-09Z_adaptive_resume500/model_1999.pt

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest "$GEN/curated/library_heldout.json" \
    --checkpoint "$CKPT" --transfer-eval --evaluation-suite "$SUITE" \
    --episode-steps 200 --episodes-per-motion 32 --seed 42 \
    --smoothness-diagnostics --output outputs/motion/generalization_heldout200 \
    --visualizer none

python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest "$GEN/curated/library_long_train.json" \
    --checkpoint "$CKPT" --transfer-eval --evaluation-suite "$SUITE" \
    --allow-eval-horizon-change --episode-steps 500 \
    --episodes-per-motion 32 --seed 42 --smoothness-diagnostics \
    --output outputs/motion/generalization_long_train500 --visualizer none
```

If `library_long_heldout.json` exists, run the same long evaluation with that manifest and a fresh `--output outputs/motion/generalization_long_heldout500`. The same original checkpoint and its adjacent `contract.json` and `config.json` are required. Use a fresh output directory each time.

The suite guard checks the exact training-reference hashes/crops against the checkpoint contract, disjoint source and reference identities for held-out clips, and the selected manifest's hashes/horizon. A longer horizon is allowed only in evaluation with explicit transfer and suite flags. All other observation/action/network/reward compatibility checks remain enforced. Training and resume keep the original strict horizon contract.

## 3. Report

Each run writes `run.json`, `metrics.json`, `episodes.json`, `library.json`, `config.json`, and `contract.json`. `run.json` identifies the suite and its hash, training/evaluation horizons, checkpoint, and missing held-out skills. `per_motion[].unique_start_frames` distinguishes repeated evaluation windows from independent starts. Compare per-motion completion, mean steps (multiply by 0.02 for seconds), joint and root tracking errors, acceleration error, and loaded-ankle speed proxy. The latter is not contact-point slip. Report completion denominators, transition-weighted tracking averages and valid smoothness sample counts. Do not treat overlapping windows as statistically independent or infer real-world robustness.

Reference baseline: Adaptive-2000 completed 251/256 training-reference episodes (98.05%) at 200 steps, with mean root position error 0.0772 m and joint acceleration error 51.53 rad/s². No held-out or long-horizon result is asserted until the actual GPU evaluations run.

## Tests

```bash
python -m unittest discover -s tests -p test_generalization.py -v
```

CPU tests cover synthetic audited bundles, split integrity, deterministic supplemental planning, curation shortages, strict compatibility, and a mocked 500-step rollout with first-episode accounting. Actual LAFAN1 screening and Isaac Lab/CUDA evaluation must be run on the user's environment. Keep motion data, manifests containing private paths, and derived media private unless redistribution is permitted.

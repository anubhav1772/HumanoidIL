# Evaluation rollout recording

Use the frozen policy with the same validated evaluation suite and `--record-eval-rollouts`. The balanced evaluation writes its normal metrics and episode list first. Then one completed candidate and one failed candidate (if present) per motion are replayed, using the original batch assignment and robot index. Candidates are selected deterministically by distance to the midpoint of valid starting frames, with ties resolved by frame then robot index. Replays are separate from the benchmark, and actual replay outcomes may differ. `selection.json` records both original and replay outcomes. The recorder stops at the first terminal step and preserves the pre-reset terminal pose.

Example inside Isaac Lab Docker, from repository root:

```bash
GEN=datasets/motion/generalization_v1
CKPT=outputs/motion/refinement_ppo/2026-12-14_15-06-09Z_adaptive_resume500/model_1999.pt
OUT=outputs/motion/generalization_long_heldout500_recorded
python -u -m humanoid_il.scripts.motion.train_multi_tracking \
    --mode eval --manifest "$GEN/curated/library_long_heldout.json" \
    --checkpoint "$CKPT" --transfer-eval --evaluation-suite "$GEN/curated/suite.json" \
    --allow-eval-horizon-change --episode-steps 500 --episodes-per-motion 32 \
    --seed 42 --smoothness-diagnostics --record-eval-rollouts --output "$OUT" --visualizer none
```

Use a fresh output directory. `metrics.json` and `episodes.json` contain only the balanced benchmark. `recordings.json` lists the replay recordings; `run.json` separates evaluation and replay physics steps. Each recording directory holds `tracking_rollout.npz`, `recording.json`, and `selection.json`. The flag requires `--mode eval`; no PPO updates occur.

Render outside the Isaac Sim process using a working MuJoCo environment and the original GMR MJCF. Run from the repository root (adjust the model path and GL backend if required):

```bash
source ../GMR/.venv/bin/activate
OUT=outputs/motion/generalization_long_heldout500_recorded
MODEL=../GMR/assets/unitree_g1/g1_mocap_29dof.xml
find "$OUT/rollouts" -name tracking_rollout.npz -print0 | while IFS= read -r -d '' file; do
    dir=$(dirname "$file")
    motion=$(basename "$(dirname "$dir")")
    MUJOCO_GL=osmesa python -m humanoid_il.scripts.motion.visualize_tracking \
        --rollout "$file" --model "$MODEL" --output "$dir/render" \
        --label "Held-out | $motion" --fps 25 --video-only || break
done
```

If rendering fails, keep the recorded NPZ and retry with a new render directory and compatible backend (e.g. EGL or OSMesa). The MP4 depicts the actual PhysX rollout replayed kinematically in MuJoCo next to the reference; it is not a MuJoCo dynamics experiment. Keep recordings private unless redistribution is permitted. Verify the replay terminal status before describing a demonstration as successful.

CPU tests: `python -m unittest discover -s tests -p test_evaluation_recording.py -v`. Actual simulation recording and rendering require integration validation.

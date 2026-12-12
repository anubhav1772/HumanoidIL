# DAgger: iterative supervised policy learning

This implementation adds new modules only. It uses the existing G1 environment,
RLExpert, BC MLP, runtime contract, original processed dataset, BC optimizer,
logging and checkpoint format. No reward or simulator changes are required.

## Algorithm

Start from the frozen BC-Full checkpoint. For every pre-step actor observation,
query both policies, sample one Bernoulli teacher-control mask per environment
per policy step, and execute the selected raw action. This is policy switching,
not a convex interpolation of actions. The stored target is always the expert's
raw action. Snapshot observations and all actions before stepping. Store reward,
done and timeout after stepping, using the current timeout buffer. All policy
inference is frozen during collection.

Train from the parent checkpoint on a uniformly shuffled concatenation of the
original full training split and all completed DAgger rounds, with the original
observation-normalizer buffers unchanged. Reset AdamW each iteration; use MSE and
a fixed number of full batches (drop the shuffled partial batch). No new data
are appended to the original dataset. The original validation split is used for
monitoring; the original test split is not used for fitting or model selection.
The original training mean-action baseline remains fixed for comparability.

The recommended first experiment is beta=0, 512 envs, 1000 steps, default
randomization and naturally sampled commands, 2500 updates, batch size 4096,
learning rate 1e-4, three rounds with independent collection seeds 3001–3003.
These are initial hyperparameters, not tuned or established optimal values.
Each round stores about 2.36 GB (2.20 GiB) of arrays. Keep at least 8 GB free
for three rounds plus checkpoint/log overhead. Data are memory-mapped; the
trainer need not load the whole aggregate into RAM. Training access is shuffled
and may be disk-I/O limited.

## Setup and smoke test

From the repository root inside the established Isaac Lab container:

```bash
source /opt/isaaclab-venv/bin/activate
PY=/opt/isaaclab-venv/bin/python
LAB=/workspace/isaaclab/isaaclab.sh
$PY -m unittest discover -s tests -p test_dagger.py -v
BASE=outputs/bc/g1_bc_full/checkpoints/best.pt
$LAB -p -m humanoid_il.scripts.dagger.collect_dagger \
    --student-checkpoint "$BASE" --iteration 1 --beta 0 \
    --num_envs 4 --steps 200 --seed 3999 --visualizer none \
    --output datasets/dagger/g1_smoke
```

The `--checkpoint` inherited from `add_expert_args` denotes the original expert
(default `checkpoints/g1/expert/policy.pt`). Verify that `metadata.json` reports
`status=complete`, 800 transitions and zero teacher-control actions. Never use
the smoke data as a production DAgger round. A small CPU/mock test does not
establish compatibility with the live simulator; the smoke test is required.

## First iteration

```bash
$LAB -p -m humanoid_il.scripts.dagger.collect_dagger \
    --student-checkpoint "$BASE" --iteration 1 --beta 0 \
    --num_envs 512 --steps 1000 --seed 3001 --visualizer none \
    --output datasets/dagger/g1_round_01
$PY -m humanoid_il.scripts.dagger.train_dagger \
    --student-checkpoint "$BASE" --iteration 1 \
    --rounds datasets/dagger/g1_round_01 \
    --output outputs/dagger/g1_iter_01 --updates 2500 --logger wandb
$PY -m humanoid_il.scripts.dagger.train_dagger \
    --student-checkpoint "$BASE" --iteration 1 --control \
    --output outputs/dagger/g1_control_01 --updates 2500 --logger wandb
```

The continued-BC control has the same architecture, initialization, optimizer
reset, learning rate, batch size and update count, but sees only original data.
Use `last.pt` as the fixed-budget endpoint for both branches, not `best_offline.pt`.
`best_offline.pt` is saved for diagnostic purposes only. Validation MSE can move
in a different direction from closed-loop performance. `epoch` in compatible
checkpoints denotes the DAgger iteration, not a complete data pass. DAgger
checkpoints retain original `dataset_contract`; `evaluate_bc --split train`
therefore evaluates the original train split, not the DAgger aggregate.

## Next iterations

Repeat collection with `--iteration 2 --seed 3002` and student
`outputs/dagger/g1_iter_01/checkpoints/last.pt`, output
`datasets/dagger/g1_round_02`. For training use the same parent and pass
`--rounds datasets/dagger/g1_round_01 datasets/dagger/g1_round_02`, output
`outputs/dagger/g1_iter_02`. Repeat for iteration 3 with seed 3003, parent
iteration 2, and all three round directories in order. Continue the matched
control from its previous `last.pt` with `--control` and the new iteration.

All inputs must be retained; training refuses missing, incomplete, duplicate,
out-of-order or incompatible rounds. It checks the original teacher hash and
latest round's parent checkpoint hash; prior round manifest hashes must match
those recorded in the parent checkpoint. Array shapes and dtypes are checked,
and all new observations and expert labels are scanned for finiteness. Labels
with magnitude above the smaller of `--label-max-abs` (default 100) and the
runtime action clipping limit cause training to reject the round, not silently
clip or drop rows. Investigate extreme labels before training. Collection itself
retains finite raw labels for diagnosis. Manifests are not content hashes of all
large NPY files; keep round directories immutable. No automatic process-killing
or mid-round resume is implemented. Failed collections cannot be trained on;
move failed directories aside and recollect with the same settings if needed.
If Isaac Sim hangs after a complete manifest and saved message, verify file
completion before terminating only that process, as with previous rollouts.

## Evaluation

Use the existing `play_bc.py --expert-disagreement` on the original expert,
BC-Full, DAgger and matched continued BC, with identical scenario settings and
held-out evaluation seeds (e.g. 2029 and 2030). For the first check, run random
commands with default randomization (omit both `--clean` and `--velocity`),
128 envs and 2000 steps. Include seed 2028 to compare with the existing benchmark,
but do not rely on it alone for generalization conclusions. Compare online MSE,
P95/P99/P99.9 transition MSE, extreme actions, rewards, tracking and failure counts.
Different student-induced distributions affect disagreement comparisons; higher
or lower MSE alone does not prove improved robustness. The original benchmark's
zero observed failures create a ceiling for this metric. Stronger perturbation
tests can be added later with identical conditions for all policies.

## Artifacts

Each collection directory contains `metadata.json` and NPY arrays for raw
observations, expert/student/executed actions, rewards, done, timeout,
teacher-control masks, episode IDs, episode steps and environment IDs. Rows are
step-major, then environment-major. Episode IDs are local to each round; the
round UUID disambiguates episodes across rounds. Only observations and expert
actions are used for training. The remaining arrays are diagnostic provenance.

Each training output contains `run.json`, `initial_validation.json`,
`history.jsonl`, `validation.json`, `validation_joints.csv`, `checkpoints/last.pt`
and `checkpoints/best_offline.pt`, plus optional W&B/TensorBoard logs. New data
and checkpoints should remain untracked, like previous experiment artifacts.

#!/usr/bin/env bash
# Execute from HumanoidIL root. RESUME=1 skips verified complete rollouts.
set -eo pipefail
ISAACLAB_ROOT=${ISAACLAB_ROOT:-/workspace/isaaclab}
ISAACLAB_VENV=${ISAACLAB_VENV:-/opt/isaaclab-venv}
source "$ISAACLAB_VENV/bin/activate"
set -u
ROOT=${1:?Usage: bash scripts/benchmark_bc.sh OUTPUT_ROOT}
SEED=${SEED:-2028}
NUM_ENVS=${NUM_ENVS:-128}
STEPS=${STEPS:-2000}
PYTHON="$ISAACLAB_VENV/bin/python"
LAUNCHER="$ISAACLAB_ROOT/isaaclab.sh"
[[ -x "$PYTHON" && -x "$LAUNCHER" ]] || { echo "Missing Python or Isaac Lab launcher" >&2; exit 1; }
EXPERT=checkpoints/g1/expert/policy.pt
E2_LONG=outputs/bc/g1_bc_512000_long/checkpoints/best.pt
FULL=outputs/bc/g1_bc_full/checkpoints/best.pt
for checkpoint in "$EXPERT" "$E2_LONG" "$FULL"; do
    [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
done
if [[ -e "$ROOT" && ${RESUME:-0} != 1 ]]; then
    echo "Choose a new output root or set RESUME=1: $ROOT" >&2
    exit 1
fi
mkdir -p "$ROOT"

# Existing outputs must match the requested experiment. Never overwrite or delete them.
check_complete() {
    "$PYTHON" - "$@" <<'PYTHON_CODE'
import hashlib
import json
import sys
from pathlib import Path

path, checkpoint, kind, seed, num_envs, steps, clean, disagreement, *velocity = sys.argv[1:]
path = Path(path)
try:
    run = json.loads((path / 'run.json').read_text())
    metrics = json.loads((path / 'metrics.json').read_text())
    expected = dict(status='complete', policy=kind, seed=int(seed), num_envs=int(num_envs),
                    requested_steps=int(steps), clean=clean == '1',
                    fixed_velocity=list(map(float, velocity)) if velocity else None,
                    checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                    expert_disagreement=disagreement == '1')
    for key, value in expected.items():
        if run.get(key) != value:
            raise ValueError(f'{key}: expected {value!r}, found {run.get(key)!r}')
    for key, value in dict(steps=int(steps), transitions=int(num_envs)*int(steps)).items():
        if metrics.get(key) != value:
            raise ValueError(f'metrics {key} mismatch')
    files = ['steps.csv', 'episodes.csv']
    if disagreement == '1':
        files += ['disagreement.json', 'disagreement_joints.csv', 'disagreement.npz']
        diagnostic = json.loads((path / 'disagreement.json').read_text())
        if diagnostic.get('transitions') != int(num_envs)*int(steps):
            raise ValueError('disagreement transition count mismatch')
        reference_hash = hashlib.sha256(Path('checkpoints/g1/expert/policy.pt').read_bytes()).hexdigest()
        if run.get('reference_expert_checkpoint_sha256') != reference_hash:
            raise ValueError('reference expert hash mismatch')
    for file in files:
        if not (path / file).is_file() or not (path / file).stat().st_size:
            raise ValueError(f'missing or empty {file}')
except (OSError, ValueError, TypeError) as exc:
    sys.exit(f'Cannot resume {path}: {exc}. Move this run aside before retrying.')
PYTHON_CODE
}
run_case() {
    local name=$1; shift
    for policy in expert e2_long full; do
        local kind=student checkpoint extra=()
        case "$policy" in
            expert) kind=expert; checkpoint=$EXPERT ;;
            e2_long) checkpoint=$E2_LONG ;;
            full) checkpoint=$FULL ;;
        esac
        if [[ "$kind" == student && ${DISAGREEMENT:-0} == 1 ]]; then extra+=(--expert-disagreement); fi
        local output="$ROOT/$name/$policy" clean=0 diagnostic=0
        local velocity=()
        if [[ ${1:-} == --clean ]]; then clean=1; fi
        if [[ ${2:-} == --velocity ]]; then velocity=("$3" "$4" "$5"); fi
        if [[ ${#extra[@]} -gt 0 ]]; then diagnostic=1; fi
        if [[ -e "$output" ]]; then
            check_complete "$output" "$checkpoint" "$kind" "$SEED" "$NUM_ENVS" "$STEPS" "$clean" "$diagnostic" "${velocity[@]}"
            echo "[SKIP complete] $output"
            continue
        fi
        echo "[START] $output"
        "$LAUNCHER" -p -m humanoid_il.scripts.bc.play_bc --policy "$kind" --checkpoint "$checkpoint" \
            --output "$output" --num_envs "$NUM_ENVS" --steps "$STEPS" --seed "$SEED" \
            --visualizer none "$@" "${extra[@]}"
    done
}
run_case standing --clean --velocity 0.0 0.0 0.0
run_case slow --clean --velocity 0.2 0.0 0.0
run_case forward --clean --velocity 0.5 0.0 0.0
run_case fast --clean --velocity 1.0 0.0 0.0
run_case backward --clean --velocity -0.3 0.0 0.0
run_case lateral --clean --velocity 0.0 0.3 0.0
run_case turn --clean --velocity 0.0 0.0 0.5
run_case combined --clean --velocity 0.5 0.2 0.3
run_case random_clean --clean
run_case random_default

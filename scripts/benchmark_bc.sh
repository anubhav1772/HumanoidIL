#!/usr/bin/env bash
# Execute from HumanoidIL root. Set DISAGREEMENT=1 after integrating the optional flag.
set -euo pipefail
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/workspace/isaaclab}"
ISAACLAB_VENV="${ISAACLAB_VENV:-/opt/isaaclab-venv}"
source "$ISAACLAB_VENV/bin/activate"
ROOT=${1:?Usage: bash scripts/benchmark_bc.sh OUTPUT_ROOT}
SEED=${SEED:-2028}
NUM_ENVS=${NUM_ENVS:-128}
STEPS=${STEPS:-2000}
PYTHON=${PYTHON:-python}
EXPERT=checkpoints/g1/expert/policy.pt
E2_LONG=outputs/bc/g1_bc_512000_long/checkpoints/best.pt
FULL=outputs/bc/g1_bc_full/checkpoints/best.pt
for checkpoint in "$EXPERT" "$E2_LONG" "$FULL"; do
    [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
done
[[ ! -e "$ROOT" ]] || { echo "Choose a new output root: $ROOT" >&2; exit 1; }
mkdir -p "$ROOT"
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
        "$ISAACLAB_ROOT/isaaclab.sh" -p -m humanoid_il.scripts.bc.play_bc --policy "$kind" --checkpoint "$checkpoint" \
            --output "$ROOT/$name/$policy" --num_envs "$NUM_ENVS" --steps "$STEPS" --seed "$SEED" \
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

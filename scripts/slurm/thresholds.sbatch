#!/bin/bash
#SBATCH --job-name=rmt-thresholds
#SBATCH --partition=short
#SBATCH --array=0-5
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# Amendment 9.2: regime thresholds for the six new shapes, one shape per array task,
# resumable. Task i runs shape i of the A9.2 list with seed 0 + i, as one full run
# would. Progress is checkpointed to $RMT_ROOT/thresholds_parts/ every 5 simulations;
# resubmitting the same task resumes from there and gives bit-identical results, as
# long as the CPU count (hence the BLAS threads) is unchanged. REPS=500 on a resubmit
# applies the A9.2 fallback: the first 500 simulations of the same stream.
# Reads no weights.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

SHAPES=(2560x2560 2560x10240 4096x4096 4096x16384 5120x5120 5120x20480)
SHAPE="${SHAPES[$SLURM_ARRAY_TASK_ID]}"
REPS="${REPS:-1000}"
echo "shape $SHAPE reps $REPS"
"$PY" -u scripts/derive_regime_thresholds.py --shapes "${SHAPES[@]}" --only "$SHAPE" --reps "$REPS" --seed 0 \
    --out regime_thresholds_pythia_large.json --parts-dir "$RMT_ROOT/thresholds_parts" --checkpoint-every 5
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z')"

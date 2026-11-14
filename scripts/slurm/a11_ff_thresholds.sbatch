#!/bin/bash
#SBATCH --job-name=rmt-a11-ffth
#SBATCH --partition=short
#SBATCH --array=0-7
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A11.3 thresholds of the fixed-retained-fraction statistic, one shape per task (1000 Gaussian +
# 6-spike simulations for the 768 and 2048 shapes, 200 for 4096 and 5120; all five f from one
# spectrum). Output: $RMT_OUTPUT_DIR/a11_ff_thresholds_<shape>.json. Commit before a11_post.sbatch.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
SHAPES=(768x768 768x3072 2048x2048 2048x8192 4096x4096 4096x16384 5120x5120 5120x20480)
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
rc=0
env PYTHONPATH=src "$PY" -u scripts/a11.py ff-thresholds --shape "${SHAPES[$i]}" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

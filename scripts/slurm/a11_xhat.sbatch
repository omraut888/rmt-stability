#!/bin/bash
#SBATCH --job-name=rmt-a11-xhat
#SBATCH --partition=short
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A11.1 (S2): x_hat / x_c of every outlier of every step143000 matrix, from the extension's
# singular values in $RMT_OUTPUT_DIR/ext_<model>_step143000_full.json. Task 0: 1b (2048 shapes);
# task 1: 12b (5120 shapes). 160m (768 shapes) runs on the Mac from the Stage 1 cache.
# Output: $RMT_OUTPUT_DIR/a11_xhat_<model>.json. Commit all three before a11_control.sbatch.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
MODELS=(1b 12b)
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
rc=0
env PYTHONPATH=src "$PY" -u scripts/a11.py xhat --model "${MODELS[$i]}" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

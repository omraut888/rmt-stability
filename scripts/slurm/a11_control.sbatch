#!/bin/bash
#SBATCH --job-name=rmt-a11-control
#SBATCH --partition=short
#SBATCH --array=0-35%6
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A11.1 rank-matched Gaussian control: task i is cell i of a11.cells() (6 shapes x 3 r levels
# x 2 strength families), 100 matrices each through the unchanged pipeline. No downloads.
# S2 cells refuse to start unless results/extension/a11_xhat_{160m,1b,12b}.json are committed.
# Output: $RMT_OUTPUT_DIR/a11_control_cell<ii>.json; a resubmitted task resumes from its .partial.json.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
rc=0
env PYTHONPATH=src "$PY" -u scripts/a11.py control --cell "$i" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

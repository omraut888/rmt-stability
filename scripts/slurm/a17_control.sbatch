#!/bin/bash
#SBATCH --job-name=rmt-a17-control
#SBATCH --partition=short
#SBATCH --array=24-35%12
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A17.3: task i is cell i of a11.cells(). The default array, 24-35, is the twelve 5120 cells
# (5120 x 5120 and 5120 x 20480); the Mac runs cells 0-23. Each task runs the planted-rank sweep
# (A17.3 steps 1-6), then the 100 confirmation replicates (step 7). No downloads.
# Output: $RMT_OUTPUT_DIR/a17_sweep_cell<ii>.json and a17_control_cell<ii>.json; a resubmitted task
# resumes from its .partial.json, and a finished step is skipped.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
ii=$(printf '%02d' "$i")
rc=0
if [ ! -f "$RMT_OUTPUT_DIR/a17_sweep_cell$ii.json" ]; then
    env PYTHONPATH=src "$PY" -u scripts/a17.py sweep --cell "$i" || rc=$?
fi
if [ "$rc" -eq 0 ] && [ ! -f "$RMT_OUTPUT_DIR/a17_control_cell$ii.json" ]; then
    env PYTHONPATH=src "$PY" -u scripts/a17.py confirm --cell "$i" || rc=$?
fi
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

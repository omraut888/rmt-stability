#!/bin/bash
#SBATCH --job-name=rmt-a11-desc
#SBATCH --partition=short
#SBATCH --array=24-35%6
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A15: ECDF - MP curves and the A11.3 statistic on re-simulated A11.1 controls. Task i is cell i;
# only the 5120 cells (24-35) run here, the 768 and 2048 cells (0-23) run on the Mac.
# Each task re-simulates replicates 0-9 from SeedSequence([11, i, j]) and checks them against the
# committed results/extension/a11_control_cell<ii>.json before computing anything new (A15.1).
# Needs the committed control cells, a11_ff_thresholds_*.json and a11_xhat_12b.json. No downloads.
# Output: $RMT_OUTPUT_DIR/a11_control_desc_cell<ii>.json; a resubmitted task resumes from its .partial.json.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
rc=0
env PYTHONPATH=src "$PY" -u scripts/a11.py control-desc --cell "$i" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

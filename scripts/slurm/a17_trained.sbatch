#!/bin/bash
#SBATCH --job-name=rmt-a17-trained
#SBATCH --partition=short
#SBATCH --array=0-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A17.4: ECDF curve summaries (sigma_hat and best-case) of every trained matrix of the six A11
# shapes at step72000 and step143000. Task 0, 1, 2 = Pythia-1B, 1.4B, 12B. Reads the singular values
# in $RMT_OUTPUT_DIR/ext_<model>_<step>_full.json (written by the extension; not committed). No
# downloads. Pythia-160M runs on the Mac. Output: $RMT_OUTPUT_DIR/a17_trained_<model>.json.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
models=(1b 1.4b 12b)
m="${models[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
for rev in step72000 step143000; do
    [ -f "$RMT_OUTPUT_DIR/ext_${m}_${rev}_full.json" ] || { echo "missing ext_${m}_${rev}_full.json" >&2; exit 1; }
done
rc=0
env PYTHONPATH=src "$PY" -u scripts/a17.py trained --model "$m" --src-dir "$RMT_OUTPUT_DIR" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

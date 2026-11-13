#!/bin/bash
#SBATCH --job-name=rmt-ext
#SBATCH --partition=short
#SBATCH --array=0-35%6
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# Step 5 of A9.8's order: scripts/extension_run.py, one Pythia model at one A9.1
# checkpoint per array task. Files are chosen by A9.10.2 from lfs_hash_audit.json
# (and the committed provenance record for 12B step143000), checked against their
# audited SHA-256, analysed and deleted. Results go to $RMT_OUTPUT_DIR.
#
# TASKSET=counted (default): 1B, 1.4B, 6.9B, 12B at all nine checkpoints, 36 tasks,
#   largest first: 0-8 12b, 9-17 6.9b, 18-26 1.4b, 27-35 1b, each in the order
#   step0 step128 step256 step512 step1000 step8000 step36000 step72000 step143000.
# TASKSET=explore28: Pythia-2.8B, exploratory replication only (A9.10.3), 8 tasks:
#   0 step0 (writes the 2.8B restart reference), 1-5 step128..step8000 (F16 shards),
#   6 step36000, 7 step72000. step143000 has no verified file (A9.10.2) and is not run.
#   Submit task 0 first, then 1-7 with --dependency=afterok on it.
# A rerun of an interrupted task resumes from its partial record.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

REVS=(step0 step128 step256 step512 step1000 step8000 step36000 step72000 step143000)
TASKSET="${TASKSET:-counted}"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
case "$TASKSET" in
    counted)
        MODELS=(12b 6.9b 1.4b 1b)
        MODEL="${MODELS[$((i / 9))]}"; REV="${REVS[$((i % 9))]}" ;;
    explore28)
        MODEL=2.8b; R28=(step0 step128 step256 step512 step1000 step8000 step36000 step72000); REV="${R28[$i]}" ;;
    *) echo "unknown TASKSET=$TASKSET" >&2; exit 1 ;;
esac
echo "taskset $TASKSET task $i: pythia-$MODEL $REV; stream dir ${RMT_STREAM_DIR:-unset}, budget ${RMT_STREAM_BUDGET_GB:-unset} GB"
rc=0
env PYTHONPATH=src "$PY" -u scripts/extension_run.py --model "$MODEL" --revision "$REV" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

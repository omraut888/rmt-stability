#!/bin/bash
#SBATCH --job-name=rmt-step0
#SBATCH --partition=short
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# Step 4 of A9.8's order: the A9.3 step-0 instrument check and the A9.7 (v)
# step-0 integrity hashing, one Pythia model per array task:
#   0 1b (2.09 GB), 1 1.4b (2.93 GB), 2 2.8b (5.68 GB), 3 6.9b (13.85 GB), 4 12b (23.84 GB)
# Each task downloads that model's step0 fp16 .bin files at the pinned commit into
# $RMT_STREAM_DIR, analyses them and deletes them. Results go to $RMT_OUTPUT_DIR
# ($RMT_ROOT/outputs), never into the repo checkout. Refuses to start unless the
# A9.4 format check is committed with verdict PASS, or if a result exists.
# Reads no checkpoint other than step0.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

MODELS=(1b 1.4b 2.8b 6.9b 12b)
MODEL="${MODELS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
echo "model pythia-$MODEL; stream dir ${RMT_STREAM_DIR:-unset}, budget ${RMT_STREAM_BUDGET_GB:-unset} GB"
rc=0
env PYTHONPATH=src "$PY" -u scripts/step0_extension.py --model "$MODEL" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

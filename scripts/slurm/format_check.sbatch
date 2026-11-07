#!/bin/bash
#SBATCH --job-name=rmt-format
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%j.out
# Amendment 9.4 format check, step 3 of A9.8's order: Pythia-1B step36000 at its
# pinned commit (hf_meta.json), every matrix computed from model.safetensors (F32)
# and pytorch_model.bin (fp16). Downloads about 6.1 GB into $RMT_STREAM_DIR and
# deletes it afterwards. Writes format_check.json and format_check_full.json to
# $RMT_OUTPUT_DIR ($RMT_ROOT/outputs), outside the repo. Exit code 0 = PASS (the fp16 .bin
# files are used throughout), 2 = STOP (a gate decision differs: report it before
# anything else is read). Refuses to run if format_check.json already exists.
# Reads no H6 or H7 checkpoint.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

echo "stream dir ${RMT_STREAM_DIR:-unset}, budget ${RMT_STREAM_BUDGET_GB:-unset} GB"
rc=0
env PYTHONPATH=src "$PY" -u scripts/format_check.py "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

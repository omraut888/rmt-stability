#!/bin/bash
#SBATCH --job-name=rmt-format28
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%j.out
# A9.10.2 for the 2.8B exploratory replication: the A9.4 procedure on Pythia-2.8B
# step72000, model.safetensors (F16) against pytorch_model.bin (fp16), both unique to
# the branch and checked against their audited SHA-256 (format_check.py --model 2.8b).
# About 11.1 GB. Exit 0 PASS, 2 STOP. Result: $RMT_OUTPUT_DIR/format_check_2.8b.json.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
rc=0
env PYTHONPATH=src "$PY" -u scripts/format_check.py --model 2.8b "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

#!/bin/bash
#SBATCH --job-name=rmt-a11-post
#SBATCH --partition=short
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A11.2 and A11.3 on the extension's stored singular values (ext_*_full.json); no downloads.
#   0: ecdf 1b   1: ecdf 12b   2: ff-real 1b   3: ff-real 1.4b   4: ff-real 6.9b   5: ff-real 12b
# ff-real needs the committed A11.3 thresholds. 160m runs on the Mac.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
CMDS=("ecdf --model 1b" "ecdf --model 12b" "ff-real --model 1b" "ff-real --model 1.4b" "ff-real --model 6.9b" "ff-real --model 12b")
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
rc=0
# shellcheck disable=SC2086
env PYTHONPATH=src "$PY" -u scripts/a11.py ${CMDS[$i]} "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

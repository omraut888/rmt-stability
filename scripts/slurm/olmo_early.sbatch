#!/bin/bash
#SBATCH --job-name=rmt-olmo-early
#SBATCH --partition=short
#SBATCH --array=0-30%8
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%A_%a.out
# A9.7 (iv): allenai/OLMo-1B-0724-hf at the 31 early branches (task i = i-th by step:
# step1000 ... step30000 with step4500 at index 4). Each task downloads one checkpoint
# (5.12 GB) at the commit pinned in hf_meta.json, checks its shards are unique to the
# branch (lfs_hash_audit_olmo.json, A9.10.2) and match their audited SHA-256, analyses
# it and deletes it. Result: $RMT_OUTPUT_DIR/olmo_early_<rev>.json.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
rc=0
env PYTHONPATH=src "$PY" -u scripts/olmo_early.py --task "$i" "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

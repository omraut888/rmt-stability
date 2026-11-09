#!/bin/bash
#SBATCH --job-name=rmt-provenance
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%j.out
# A9.10.2 provenance test for Pythia-12B step143000: cosine similarity only.
# Its three .bin shards are shared with step50000 and step58000
# (results/extension/lfs_hash_audit.json). Each shared shard is downloaded once,
# from step143000; then the eligible neighbours step49000, step51000, step57000,
# step59000 and step142000 are read one shard at a time. Every file's SHA-256 is
# checked against the audit before it is read, and each shard is deleted after
# sketching, so the stream folder holds one shard (at most about 10 GB) at a time.
# About 143 GB is downloaded in all. No spectral, gate or regime statistic is computed.
# Result: $RMT_OUTPUT_DIR/provenance_12b_step143000.json; exit 0 VALID, 2 INVALID.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

echo "stream dir ${RMT_STREAM_DIR:-unset}, budget ${RMT_STREAM_BUDGET_GB:-unset} GB"
rc=0
env PYTHONPATH=src "$PY" -u scripts/provenance_test.py --model 12b --revision step143000 "$@" || rc=$?
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z') exit $rc"
exit "$rc"

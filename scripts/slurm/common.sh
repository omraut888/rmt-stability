# Sourced by every scripts/slurm/*.sbatch, after the job has set RMT_ROOT (each
# defaults it to /projects/aiskunks/raut.om/rmt-stability when empty).
if [ -z "${RMT_ROOT:-}" ]; then
    echo "RMT_ROOT is not set: source \$RMT_ROOT/env.sh before sbatch" >&2
    exit 1
fi
if [ ! -f "$RMT_ROOT/env.sh" ]; then
    echo "no $RMT_ROOT/env.sh (RMT_ROOT=$RMT_ROOT): check RMT_ROOT" >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$RMT_ROOT/env.sh"
set -euo pipefail

REPO="${RMT_REPO:-$RMT_ROOT/repo}"
PY="${RMT_PYTHON:-$RMT_ROOT/env/bin/python}"
if [ ! -x "$PY" ]; then
    echo "no Python at $PY: check RMT_ROOT or RMT_PYTHON" >&2
    exit 1
fi
cd "$REPO"

# refuse to run on a dirty tree, so every result maps to one commit
if [ -n "$(git status --porcelain)" ]; then
    echo "refusing to run: $REPO has uncommitted changes or untracked files" >&2
    git status --short >&2
    exit 1
fi
RMT_COMMIT="$(git rev-parse HEAD)"
export RMT_COMMIT

# results go outside the checkout (scripts/outputs.py), so the tree stays clean
export RMT_OUTPUT_DIR="${RMT_OUTPUT_DIR:-$RMT_ROOT/outputs}"
mkdir -p "$RMT_OUTPUT_DIR"
rmt_check_clean() {
    if [ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]; then
        echo "WARNING: this job left $REPO dirty; move these out before the next job:" >&2
        git -C "$REPO" status --short >&2
    fi
}
trap rmt_check_clean EXIT  # jobs that set their own EXIT trap replace this one

# fixed BLAS threads (a resumed threshold run must match them to be bit-identical)
NT="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT"

echo "commit $RMT_COMMIT"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} array task ${SLURM_ARRAY_TASK_ID:-none} threads $NT"
echo "outputs $RMT_OUTPUT_DIR"
echo "python $PY ($("$PY" --version 2>&1))"
echo "start $(date '+%Y-%m-%dT%H:%M:%S%z')"

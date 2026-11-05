#!/bin/bash
#SBATCH --job-name=rmt-flock
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%j.out
# Lock test for run_h5's flock on shared storage. Submit two jobs with the same TAG:
#   sbatch scripts/slurm/flock_test.sbatch holder TAG
#   sbatch --exclude=<holder's node> scripts/slurm/flock_test.sbatch challenger TAG
# holder:     (0) warm-up: imports run_h5 (and torch) once, timed, so later helpers
#             start from a warm file cache;
#             (1) one-node test in its own folder: hold, a second process must be
#             refused, kill -9 the holder, a third must take over the stale lock;
#             (2) holds the shared lock for the challenger, and kill -9s it when told.
# challenger: on another node, must be refused while the holder lives, and must
#             take over the stale lock after the holder is killed. Gives up with a
#             FAIL if the holder reports a failure or is not ready in time.
# Each check prints PASS or FAIL; a failed check prints the helper's exit code and
# stderr. The job exits non-zero on any FAIL.
# Tunable (seconds): FLOCK_STARTUP_WAIT (one helper's start, default 300),
# FLOCK_HOLDER_WAIT (challenger waits for the holder, default 1200),
# FLOCK_CHALLENGER_WAIT (holder waits for the challenger, default 2400).
# Everything lives under $RMT_ROOT/flock_test/TAG; reads no weights.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

ROLE="${1:?usage: flock_test.sbatch holder|challenger TAG}"
TAG="${2:?usage: flock_test.sbatch holder|challenger TAG}"
STARTUP_WAIT="${FLOCK_STARTUP_WAIT:-300}"
HOLDER_WAIT="${FLOCK_HOLDER_WAIT:-1200}"
CHALLENGER_WAIT="${FLOCK_CHALLENGER_WAIT:-2400}"
D="$RMT_ROOT/flock_test/$TAG"
LOGD="$D/helpers/$ROLE"   # stdout/stderr of every helper process
mkdir -p "$D" "$LOGD"
PROBE=(env PYTHONPATH=src "$PY" -u scripts/slurm/flock_probe.py)
FAILED=0
N=0
BG=()   # background helpers to clean up on exit

pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAILED=1; }
show() {  # helper name, exit code: print its output for diagnosis
    echo "  --- helper $1: exit code $2"
    echo "  --- stdout ($LOGD/$1.out):"; { sed 's/^/  | /' "$LOGD/$1.out" | tail -n 40; } 2>/dev/null || true
    echo "  --- stderr ($LOGD/$1.err):"; { sed 's/^/  | /' "$LOGD/$1.err" | tail -n 40; } 2>/dev/null || true
}
finish() {
    echo "end $(date '+%Y-%m-%dT%H:%M:%S%z')"
    if [ "$FAILED" -eq 0 ]; then echo "ALL PASS"; else echo "SOME FAILED"; fi
    exit "$FAILED"
}
cleanup() { local p; for p in ${BG[@]+"${BG[@]}"}; do kill -9 "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
wait_for() {  # file, seconds
    local t0=$SECONDS
    while ((SECONDS - t0 < $2)); do [ -e "$1" ] && return 0; sleep 1; done
    [ -e "$1" ]
}

# warm-up: import run_h5 (and torch) once and time it; an import error fails here
warm_up() {
    local rc=0 t0=$SECONDS
    echo "warm-up: importing run_h5 (and torch) on $(hostname) ..."
    "${PROBE[@]}" import >"$LOGD/warmup.out" 2>"$LOGD/warmup.err" || rc=$?
    if [ "$rc" -ne 0 ]; then
        fail "warm-up import failed after $((SECONDS - t0)) s"; show warmup "$rc"; return 1
    fi
    echo "warm-up done in $((SECONDS - t0)) s ($(tail -n 1 "$LOGD/warmup.err"))"
}

# start a holding helper in the background; sets H; fails fast if it dies
start_holder() {  # lock dir, ready file, helper name
    local rc=0 t0=$SECONDS
    rm -f "$2"
    "${PROBE[@]}" hold "$1" "$2" >"$LOGD/$3.out" 2>"$LOGD/$3.err" &
    H=$!
    BG+=("$H")
    while [ ! -e "$2" ]; do
        if ! kill -0 "$H" 2>/dev/null; then
            wait "$H" || rc=$?
            fail "$3 exited before taking the lock (after $((SECONDS - t0)) s)"; show "$3" "$rc"; return 1
        fi
        if ((SECONDS - t0 >= STARTUP_WAIT)); then
            fail "$3 not ready after ${STARTUP_WAIT} s (still running, pid $H)"; show "$3" running
            kill -9 "$H" 2>/dev/null || true; wait "$H" 2>/dev/null || true; return 1
        fi
        sleep 1
    done
    echo "$3 holding the lock: started in $((SECONDS - t0)) s, pid $H ($(tail -n 1 "$LOGD/$3.err"))"
}

# one try; sets OUT and RC (0 acquired, 3 refused, anything else an error)
probe_try() {  # lock dir
    N=$((N + 1)); NAME="try$N"; RC=0
    OUT=$("${PROBE[@]}" try "$1" 2>"$LOGD/$NAME.err" | tee "$LOGD/$NAME.out") || RC=$?
}
expect_refused() {  # lock dir, description
    probe_try "$1"
    case "$RC" in
        3) pass "$2 refused: $OUT" ;;
        0) fail "$2 acquired a held lock: $OUT"; show "$NAME" "$RC" ;;
        *) fail "$2 errored instead of being refused"; show "$NAME" "$RC" ;;
    esac
}
# retry until acquired: flock release after kill -9 can take a moment on NFS
expect_takeover() {  # lock dir, seconds, killed pid, description
    local t0=$SECONDS
    while :; do
        probe_try "$1"
        [ "$RC" -eq 3 ] && ((SECONDS - t0 < $2)) && { sleep 1; continue; }
        break
    done
    if [ "$RC" -eq 0 ] && [[ "$OUT" == *"\"pid\": $3"* ]]; then
        pass "$4 after $((SECONDS - t0)) s: $OUT"
    elif [ "$RC" -eq 0 ]; then
        fail "$4: acquired, but the stale holder is not pid $3: $OUT"; show "$NAME" "$RC"
    elif [ "$RC" -eq 3 ]; then
        fail "$4: still refused after $2 s: $OUT"; show "$NAME" "$RC"
    else
        fail "$4: helper errored"; show "$NAME" "$RC"
    fi
}

if [ "$ROLE" = holder ]; then
    rm -f "$D"/holder.ready "$D"/holder.failed "$D"/challenger.refused "$D"/holder.killed "$D"/challenger.done
    # tell a waiting challenger if this job ends before the shared lock is ready
    trap 'cleanup; [ -e "$D/holder.ready" ] || echo "holder job ${SLURM_JOB_ID:-none} on $(hostname) ended before holding the shared lock; see its log" > "$D/holder.failed"' EXIT
    warm_up || finish

    echo "== one-node test on $(hostname)"
    L="$D/one_node"
    start_holder "$L" "$L.ready" one_node_holder || finish
    expect_refused "$L" "second process"
    kill -9 "$H"; wait "$H" 2>/dev/null || true
    echo "killed one-node holder pid $H with kill -9"
    expect_takeover "$L" 60 "$H" "stale lock of killed pid $H taken over"

    echo "== two-node test: holding $D/shared on $(hostname)"
    start_holder "$D/shared" "$D/holder.ready.tmp" shared_holder || finish
    mv "$D/holder.ready.tmp" "$D/holder.ready"
    echo "waiting up to ${CHALLENGER_WAIT} s for the challenger's first attempt"
    if wait_for "$D/challenger.refused" "$CHALLENGER_WAIT"; then
        kill -9 "$H"; wait "$H" 2>/dev/null || true
        echo "$H" > "$D/holder.killed"
        echo "killed shared holder pid $H with kill -9"
        wait_for "$D/challenger.done" 300 || fail "challenger did not report back within 300 s"
    else
        fail "no challenger within ${CHALLENGER_WAIT} s"
    fi
elif [ "$ROLE" = challenger ]; then
    warm_up || finish
    echo "waiting up to ${HOLDER_WAIT} s for the holder (tag $TAG)"
    t0=$SECONDS
    while [ ! -e "$D/holder.ready" ]; do
        if [ -e "$D/holder.failed" ]; then
            fail "holder reported a failure: $(cat "$D/holder.failed")"; finish
        fi
        if ((SECONDS - t0 >= HOLDER_WAIT)); then
            fail "holder never signalled ready within ${HOLDER_WAIT} s (no $D/holder.ready): check that the holder job with tag $TAG is running and read its log"
            finish
        fi
        sleep 2
    done
    echo "holder ready after $((SECONDS - t0)) s"
    HOST=$(sed -n 's/.*"host": "\([^"]*\)".*/\1/p' "$D/holder.ready")
    if [ "$HOST" = "$(hostname)" ]; then
        echo "WARNING same node as the holder ($HOST): resubmit with --exclude=$HOST for the two-node test"
    else
        echo "holder on $HOST, challenger on $(hostname)"
    fi
    expect_refused "$D/shared" "challenger (lock held on $HOST)"
    touch "$D/challenger.refused"
    if wait_for "$D/holder.killed" 300; then
        H=$(cat "$D/holder.killed")
        expect_takeover "$D/shared" 120 "$H" "challenger took over the stale lock of pid $H on $HOST"
    else
        fail "holder did not kill its lock process within 300 s"
    fi
    touch "$D/challenger.done"
else
    echo "unknown role $ROLE" >&2; exit 2
fi
finish

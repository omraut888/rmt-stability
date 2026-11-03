#!/bin/bash
#SBATCH --job-name=rmt-flock
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Lock test for run_h5's flock on shared storage. Submit two jobs with the same TAG:
#   sbatch scripts/slurm/flock_test.sbatch holder TAG
#   sbatch --exclude=<holder's node> scripts/slurm/flock_test.sbatch challenger TAG
# holder:     (1) one-node test in its own folder: hold, a second process must be
#             refused, kill -9 the holder, a third must take over the stale lock;
#             (2) holds the shared lock for the challenger, and kill -9s it when told.
# challenger: on another node, must be refused while the holder lives, and must
#             take over the stale lock after the holder is killed.
# Each check prints PASS or FAIL; the job exits non-zero on any FAIL.
# Everything lives under $RMT_ROOT/flock_test/TAG; reads no weights.
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

ROLE="${1:?usage: flock_test.sbatch holder|challenger TAG}"
TAG="${2:?usage: flock_test.sbatch holder|challenger TAG}"
D="$RMT_ROOT/flock_test/$TAG"
mkdir -p "$D"
PROBE=(env PYTHONPATH=src "$PY" -u scripts/slurm/flock_probe.py)
FAILED=0
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAILED=1; }
wait_for() {  # file, seconds
    local i
    for ((i = 0; i < $2; i++)); do [ -e "$1" ] && return 0; sleep 1; done
    return 1
}
try_until_acquired() {  # dir, seconds: flock release after kill -9 can take a moment on NFS
    local i out
    for ((i = 0; i < $2; i++)); do
        if out=$("${PROBE[@]}" try "$1"); then echo "$out"; return 0; fi
        sleep 1
    done
    echo "$out"
    return 1
}

if [ "$ROLE" = holder ]; then
    echo "== one-node test on $(hostname)"
    L="$D/one_node"
    rm -f "$L.ready"
    "${PROBE[@]}" hold "$L" "$L.ready" &
    H=$!
    wait_for "$L.ready" 120 || { fail "holder did not start"; exit 1; }
    if out=$("${PROBE[@]}" try "$L"); then fail "second process acquired a held lock: $out"; else pass "second process refused: $out"; fi
    kill -9 "$H"; wait "$H" 2>/dev/null || true
    if out=$(try_until_acquired "$L" 60) && [[ "$out" == *"\"pid\": $H"* ]]; then
        pass "stale lock of killed pid $H taken over: $out"
    else
        fail "stale lock not taken over after kill -9: $out"
    fi

    echo "== two-node test: holding $D/shared on $(hostname)"
    rm -f "$D"/holder.ready "$D"/challenger.refused "$D"/holder.killed "$D"/challenger.done
    "${PROBE[@]}" hold "$D/shared" "$D/holder.ready.tmp" &
    H=$!
    wait_for "$D/holder.ready.tmp" 120 || { fail "shared holder did not start"; exit 1; }
    mv "$D/holder.ready.tmp" "$D/holder.ready"
    echo "waiting up to 50 min for the challenger's first attempt"
    if wait_for "$D/challenger.refused" 3000; then
        kill -9 "$H"; wait "$H" 2>/dev/null || true
        echo "$H" > "$D/holder.killed"
        echo "killed holder pid $H with kill -9"
        wait_for "$D/challenger.done" 300 || fail "challenger did not report back"
    else
        fail "no challenger within 50 min"
        kill -9 "$H"
    fi
elif [ "$ROLE" = challenger ]; then
    wait_for "$D/holder.ready" 3000 || { fail "no holder within 50 min"; exit 1; }
    HOST=$(sed -n 's/.*"host": "\([^"]*\)".*/\1/p' "$D/holder.ready")
    if [ "$HOST" = "$(hostname)" ]; then
        echo "WARNING same node as the holder ($HOST): resubmit with --exclude=$HOST for the two-node test"
    else
        echo "holder on $HOST, challenger on $(hostname)"
    fi
    if out=$("${PROBE[@]}" try "$D/shared"); then fail "challenger acquired a lock held on $HOST: $out"; else pass "challenger refused while the holder lives: $out"; fi
    touch "$D/challenger.refused"
    wait_for "$D/holder.killed" 300 || { fail "holder never killed"; exit 1; }
    H=$(cat "$D/holder.killed")
    if out=$(try_until_acquired "$D/shared" 120) && [[ "$out" == *"\"pid\": $H"* ]]; then
        pass "challenger took over the stale lock of pid $H on $HOST: $out"
    else
        fail "challenger could not take over after kill -9 on $HOST: $out"
    fi
    touch "$D/challenger.done"
else
    echo "unknown role $ROLE" >&2; exit 2
fi
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z')"
[ "$FAILED" -eq 0 ] && echo "ALL PASS" || echo "SOME FAILED"
exit "$FAILED"

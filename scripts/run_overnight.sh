#!/usr/bin/env bash
# Overnight run: the scripts listed in STEPS below.
# A step is "script" or "label:script args"; the label names its log.
# Each step logs to results/overnight/<label>.log; a failed step is logged and
# the next one still runs. results/overnight/SUMMARY.txt collects status,
# runtime and each step's summary table.
# Only one runner at a time: results/overnight/.lock, a symlink whose target is
# the runner's pid (created atomically with it), is taken before any log is
# touched, and a second runner refuses to start. A lock whose pid is no longer a
# running run_overnight.sh is stale and is taken over.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/overnight"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY=python
# keep the Mac awake while a step runs
KEEP_AWAKE=()
command -v caffeinate >/dev/null && KEEP_AWAKE=(caffeinate -i)

mkdir -p "$OUT"
cd "$ROOT" || exit 1

LOCK="$OUT/.lock"
holder_alive() {  # is pid $1 a running run_overnight.sh (not a reused pid)?
    [ -n "$1" ] && kill -0 "$1" 2>/dev/null && ps -p "$1" -o command= | grep -q "run_overnight\.sh"
}
if ! ln -s "$$" "$LOCK" 2>/dev/null; then
    holder=$(readlink "$LOCK")
    if holder_alive "$holder"; then
        echo "another run_overnight.sh is running (pid $holder, lock $LOCK); refusing to start" >&2
        exit 1
    fi
    echo "stale lock $LOCK (pid ${holder:-unknown} is not running); taking over" >&2
    [ "$(readlink "$LOCK")" = "$holder" ] && rm -f "$LOCK"
    if ! ln -s "$$" "$LOCK" 2>/dev/null; then
        echo "another run_overnight.sh took $LOCK first; refusing to start" >&2
        exit 1
    fi
fi
trap '[ "$(readlink "$LOCK")" = "$$" ] && rm -f "$LOCK"' EXIT
SUMMARY="$OUT/SUMMARY.txt"
# STEPS=(validate_heavy_tail validate_band_stability download_checkpoints)  # run 2026-10-25
# STEPS=(
#     "validate_resampled_null_fixed_r:validate_resampled_null --fixed-r"  # null alone, true rank
#     "validate_resampled_null:validate_resampled_null"                    # full pipeline, parallel-analysis r
# )  # run 2026-10-25
# STEPS=(stage1_gate_and_regime)  # run 2026-10-27
# Amendment 2: thresholds for the 70M/410M shapes first, before any 70M/410M gate is evaluated
# STEPS=(
#     "derive_regime_thresholds_70m_410m:derive_regime_thresholds --shapes 512x512 512x2048 1024x1024 1024x4096 --out regime_thresholds_70m_410m.json"
#     "download_checkpoints_70m:download_checkpoints --model 70m"
#     "download_checkpoints_410m:download_checkpoints --model 410m"
#     "regime_trajectory_160m:regime_trajectory --model 160m"
#     "regime_trajectory_70m:regime_trajectory --model 70m"
#     "regime_trajectory_410m:regime_trajectory --model 410m"
#     "stage1_gate_and_regime_70m:stage1_gate_and_regime --model 70m --skip-c-if-ab-fail"
#     "stage1_gate_and_regime_410m:stage1_gate_and_regime --model 410m --skip-c-if-ab-fail"
# )  # run 2026-10-27
# Amendment 4 (H5): each model's step-0 sanity run before its trained run. run_h5 is resumable,
# so rerunning this script continues where it stopped. Batch size is fixed per model in run_h5.py
# (BATCH_SIZE: 70m and 160m at 2, 410m at 1) and recorded in each run's manifest.json.
# STEPS=(
#     "h5_70m_step0:run_h5 --model 70m --checkpoint step0"
#     "h5_70m_step143000:run_h5 --model 70m --checkpoint step143000 --secondary"
#     "h5_160m_step0:run_h5 --model 160m --checkpoint step0"
#     "h5_160m_step143000:run_h5 --model 160m --checkpoint step143000"
# )  # run 2026-10-27
# Amendment 4, A4.6: exploratory analyses in the declared order. PolyPythia and OLMo stream one checkpoint
# at a time (scripts/streaming.py: free-disk check before each download, then analyse, then delete) and
# are resumable per checkpoint. The OLMo thresholds come before any OLMo gate; olmo_regime refuses without them.
STEPS=(
    "trap_real_data:trap_real_data"
    "polypythia_regime:polypythia_regime"
    "derive_regime_thresholds_olmo:derive_regime_thresholds --shapes 2048x2048 2048x8192 --out regime_thresholds_olmo_1b.json"
    "olmo_regime:olmo_regime"
)
declare -a LABEL STATUS RUNTIME

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

for i in "${!STEPS[@]}"; do
    entry="${STEPS[$i]}"
    step="${entry%%:*}"
    read -ra cmd <<< "${entry#*:}"
    LABEL[$i]="$step"
    log="$OUT/$step.log"
    start=$(date +%s)
    echo "start $(stamp)" > "$log"
    echo "[$(stamp)] $step: running, log $log"
    ${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} "$PY" -u "scripts/${cmd[0]}.py" "${cmd[@]:1}" >> "$log" 2>&1
    code=$?
    end=$(date +%s)
    echo "end $(stamp) exit $code" >> "$log"
    if [ "$code" -eq 0 ]; then STATUS[$i]="ok"; else STATUS[$i]="FAILED (exit $code)"; fi
    RUNTIME[$i]=$((end - start))
    echo "[$(stamp)] $step: ${STATUS[$i]}, ${RUNTIME[$i]}s"
done

{
    echo "overnight run finished $(stamp)"
    echo "python $PY"
    echo
    for i in "${!STEPS[@]}"; do
        printf '%-32s %-20s %6ds\n' "${LABEL[$i]}" "${STATUS[$i]}" "${RUNTIME[$i]}"
    done
    for i in "${!STEPS[@]}"; do
        step="${LABEL[$i]}"
        log="$OUT/$step.log"
        echo
        echo "===== $step: ${STATUS[$i]}, ${RUNTIME[$i]}s ====="
        if grep -q '^summary' "$log"; then
            sed -n '/^summary/,$p' "$log"
        else
            echo "(no summary table; last 20 lines of log)"
            tail -n 20 "$log"
        fi
    done
} > "$SUMMARY"
echo "summary written to $SUMMARY"

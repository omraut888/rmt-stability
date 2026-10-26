#!/usr/bin/env bash
# Overnight run: the scripts listed in STEPS below.
# Each step logs to results/overnight/<step>.log; a failed step is logged and
# the next one still runs. results/overnight/SUMMARY.txt collects status,
# runtime and each step's summary table.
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
SUMMARY="$OUT/SUMMARY.txt"
# STEPS=(validate_heavy_tail validate_band_stability download_checkpoints)  # run 2026-10-25
STEPS=(validate_resampled_null)
declare -a STATUS RUNTIME

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

for i in "${!STEPS[@]}"; do
    step="${STEPS[$i]}"
    log="$OUT/$step.log"
    start=$(date +%s)
    echo "start $(stamp)" > "$log"
    echo "[$(stamp)] $step: running, log $log"
    ${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} "$PY" -u "scripts/$step.py" >> "$log" 2>&1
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
        printf '%-26s %-20s %6ds\n' "${STEPS[$i]}" "${STATUS[$i]}" "${RUNTIME[$i]}"
    done
    for i in "${!STEPS[@]}"; do
        step="${STEPS[$i]}"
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

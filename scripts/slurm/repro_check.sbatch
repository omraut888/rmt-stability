#!/bin/bash
#SBATCH --job-name=rmt-repro
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --chdir=/projects/aiskunks/raut.om/rmt-stability
#SBATCH --output=logs/%x-%j.out
# Re-derive the 512 x 512 regime thresholds on Explorer (1000 simulations, seed 0,
# as in results/synthetic/regime_thresholds_70m_410m.json, where 512x512 is the
# first shape) and report the largest difference from the committed values.
# Writes only under $RMT_ROOT/repro/; reads no weights.
export RMT_ROOT="${RMT_ROOT:-/projects/aiskunks/raut.om/rmt-stability}"
source "${RMT_REPO:-$RMT_ROOT/repo}/scripts/slurm/common.sh"

OUT="$RMT_ROOT/repro/$SLURM_JOB_ID"
"$PY" -u scripts/derive_regime_thresholds.py --shapes 512x512 --reps 1000 --seed 0 \
    --out regime_thresholds_512x512_explorer.json --out-dir "$OUT"

"$PY" - "$OUT/regime_thresholds_512x512_explorer.json" <<'PYEOF'
import json, sys
new = json.load(open(sys.argv[1]))["thresholds"]["512x512"]
old = json.load(open("results/synthetic/regime_thresholds_70m_410m.json"))["thresholds"]["512x512"]
rows = []
for k in sorted(old):
    if k == "runtime_s":
        continue
    a, b = old[k], new[k]
    for i, (x, y) in enumerate(zip(a, b) if isinstance(a, list) else [(a, b)]):
        rows.append((abs(y - x), abs(y - x) / abs(x), k + (f"[{i}]" if isinstance(a, list) else ""), x, y))
print("\nsummary: Explorer vs committed 512x512 thresholds")
for d, r, k, x, y in rows:
    print(f"  {k:16s} committed {x:.10g}  explorer {y:.10g}  abs diff {d:.3g}  rel {r:.3g}")
d, r, k, _, _ = max(rows)
print(f"largest absolute difference {d:.3g} ({k}, relative {r:.3g})")
print("IDENTICAL" if d == 0 else "DIFFERENT (see above)")
PYEOF
echo "end $(date '+%Y-%m-%dT%H:%M:%S%z')"

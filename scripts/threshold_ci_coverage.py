"""Exact coverage of the order-statistic intervals reported for the 99th-percentile thresholds.

derive_regime_thresholds.quantile_ci (also used by a11.py for the fixed-fraction thresholds) returns
[X_(a), X_(b)] of the n simulated values, with lo = binom.ppf(0.025, n, 0.99), hi = binom.ppf(0.975, n, 0.99),
a = max(lo - 1, 0) + 1 and b = min(hi, n - 1) + 1 (1-based order statistics). For continuous statistics the
number B of simulated values below the true 99th percentile is Binomial(n, 0.99), so the interval covers it
with probability P(a <= B <= b - 1), whatever the distribution. When b = n the upper endpoint is the sample
maximum, and coverage cannot exceed 1 - 0.99^n.

Reads every threshold record (results/synthetic/regime_thresholds*.json and
results/extension/a11_ff_thresholds_*.json) for its number of simulations, and writes
results/synthetic/threshold_ci_coverage.json (refuses to overwrite). Computes no threshold.
"""
import json
import sys
from pathlib import Path

from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from derive_regime_thresholds import quantile_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
Q, LEVEL = 0.99, 0.95


def indices(n):
    lo = int(binom.ppf((1 - LEVEL) / 2, n, Q))
    hi = int(binom.ppf((1 + LEVEL) / 2, n, Q))
    return max(lo - 1, 0) + 1, min(hi, n - 1) + 1


def coverage(n):
    a, b = indices(n)
    return float(binom.cdf(b - 1, n, Q) - binom.cdf(a - 1, n, Q))


def check_indices(n):
    """The order statistics quantile_ci returns for 1..n are X_(a) and X_(b)."""
    a, b = indices(n)
    lo, hi = quantile_ci(list(range(1, n + 1)))
    return (int(lo), int(hi)) == (a, b)


def main():
    out = ROOT / "results" / "synthetic" / "threshold_ci_coverage.json"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    files = sorted((ROOT / "results" / "synthetic").glob("regime_thresholds*.json")) + \
        sorted((ROOT / "results" / "extension").glob("a11_ff_thresholds_*.json"))
    recs = {}
    for f in files:
        d = json.loads(f.read_text())
        ns = sorted({v for v in _reps(d)})
        recs[str(f.relative_to(ROOT))] = ns
    ns = sorted({n for v in recs.values() for n in v})
    res = dict(purpose="exact distribution-free coverage of the reported 99th-percentile threshold intervals",
               quantile=Q, nominal_level=LEVEL,
               by_n={str(n): dict(order_statistics=list(indices(n)), coverage=coverage(n),
                                  upper_is_sample_maximum=indices(n)[1] == n, max_possible_if_upper_is_max=1 - Q ** n,
                                  index_rule_reproduced=check_indices(n)) for n in ns},
               files=recs)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["by_n"], indent=1))


def _reps(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("reps", "n_sims") and isinstance(v, int):
                yield v
            else:
                yield from _reps(v)
    elif isinstance(d, list):
        for v in d:
            yield from _reps(v)


if __name__ == "__main__":
    main()

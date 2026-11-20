"""Lower- and upper-tail misses of the 90-comparison null coverages, from the committed records.

Each coverage record stores, per comparison, `side`: -1 if the observed overlap is below the null band,
0 inside, +1 above (validate_heavy_tail.py and the others). This script counts the misses by side, overall,
per spike and per rho, without rerunning anything, and checks every count against the hits and
n_below_band / n_above_band stored in the record's summary where present.

The 90 comparisons of a condition are 6 spikes x 5 rho x 3 seeds. The six spikes of one (seed, rho)
share a matrix pair, so the comparisons are not independent; the Wilson intervals stored in the records
treat them as if they were. This script adds a cluster count: the number of (seed, rho) pairs (15 per
condition) with at least one miss.

Sources:
  results/synthetic/synthetic_validation_rho.json       Gaussian, w = 0 (one condition)
  results/synthetic/synthetic_validation_rho_w2.json    Gaussian, w = 2 (one condition)
  results/synthetic/validate_heavy_tail.json            parametric null under six noise conditions
  results/synthetic/validate_resampled_null.json        residual-resampled null, parallel-analysis rank
  results/synthetic/validate_resampled_null_fixed_r.json  residual-resampled null, true rank
  results/stage1/stage1_gate_and_regime.json            criterion (c): matched noise from Pythia-160M residuals

Output: results/synthetic/coverage_tails.json (refuses to overwrite).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "synthetic" / "coverage_tails.json"
SYN = ROOT / "results" / "synthetic"


def _cells_nested(runs):
    """{seed: {rho: cell}} -> [(seed, rho, cell)]"""
    return [(s, r, c) for s, by in runs.items() for r, c in by.items()]


def _cells_flat(cells):
    """{"seed/rho": cell} -> [(seed, rho, cell)]"""
    return [(*k.split("/"), c) for k, c in cells.items()]


def tally(triples):
    """Counts of hits and misses by side, per spike, per rho, and clusters with a miss."""
    sides = [(s, r, i, v) for s, r, c in triples for i, v in enumerate(c["side"])]
    n_spikes = max(i for _, _, i, _ in sides) + 1
    rhos = sorted({r for _, r, _, _ in sides}, key=float)
    res = dict(total=len(sides), hits=sum(v == 0 for *_, v in sides), below=sum(v == -1 for *_, v in sides),
               above=sum(v == 1 for *_, v in sides))
    res["per_spike"] = [dict(below=sum(v == -1 for _, _, i, v in sides if i == k),
                             above=sum(v == 1 for _, _, i, v in sides if i == k)) for k in range(n_spikes)]
    res["per_rho"] = {r: dict(below=sum(v == -1 for _, rr, _, v in sides if rr == r),
                              above=sum(v == 1 for _, rr, _, v in sides if rr == r)) for r in rhos}
    clusters = {(s, r) for s, r, _, _ in sides}
    res["clusters"] = len(clusters)
    res["clusters_with_a_miss"] = len({(s, r) for s, r, _, v in sides if v != 0})
    return res


def check(name, t, summary):
    """Assert the recount agrees with whatever the record's summary stores."""
    if "coverage_hits" in summary:
        assert t["hits"] == summary["coverage_hits"], f"{name}: hits {t['hits']} != {summary['coverage_hits']}"
    if "coverage_total" in summary:
        assert t["total"] == summary["coverage_total"], f"{name}: total"
    if "n_below_band" in summary:
        assert (t["below"], t["above"]) == (summary["n_below_band"], summary["n_above_band"]), f"{name}: sides"
    if "coverage_overall" in summary:
        assert abs(t["hits"] / t["total"] - summary["coverage_overall"]) < 1e-12, f"{name}: coverage_overall"


def collect(syn=SYN, stage1=ROOT / "results" / "stage1" / "stage1_gate_and_regime.json"):
    out = {}
    for key, fname in (("gaussian_w0", "synthetic_validation_rho.json"), ("gaussian_w2", "synthetic_validation_rho_w2.json")):
        d = json.loads((Path(syn) / fname).read_text())
        t = tally(_cells_nested(d["runs"]))
        check(key, t, d["summary"])
        out[key] = dict(source=f"results/synthetic/{fname}", **t)
    for key, fname in (("parametric", "validate_heavy_tail.json"), ("resampled_pa_rank", "validate_resampled_null.json"),
                       ("resampled_true_rank", "validate_resampled_null_fixed_r.json")):
        d = json.loads((Path(syn) / fname).read_text())
        out[key] = {}
        for cond, runs in d["runs"].items():
            t = tally(_cells_nested(runs))
            check(f"{key}/{cond}", t, d["summary"][cond])
            out[key][cond] = dict(source=f"results/synthetic/{fname}", **t)
    d = json.loads(Path(stage1).read_text())["regime_c"]
    out["criterion_c_160m"] = {}
    for typ, v in d.items():
        t = tally(_cells_flat(v["cells"]))
        check(f"criterion_c/{typ}", t, v)
        out["criterion_c_160m"][typ] = dict(source="results/stage1/stage1_gate_and_regime.json", **t)
    return out


def main(out=OUT):
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    res = dict(note="Misses of the null coverages by side (below / above the band), recounted from the stored "
                    "per-comparison `side` values and checked against each record's summary. The six spikes of one "
                    "(seed, rho) share a matrix pair, so the 90 comparisons are dependent; `clusters_with_a_miss` "
                    "counts the (seed, rho) pairs with any miss.", coverage=collect())
    out.write_text(json.dumps(res, indent=1))

    def line(name, t):
        print(f"{name:34s} {t['hits']:3d}/{t['total']}  below {t['below']:3d}  above {t['above']:3d}  "
              f"clusters with a miss {t['clusters_with_a_miss']}/{t['clusters']}")
    for k, v in res["coverage"].items():
        if "total" in v:
            line(k, v)
        else:
            for c, t in v.items():
                line(f"{k}/{c}", t)
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())

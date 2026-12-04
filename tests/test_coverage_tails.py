"""coverage_tails.py: recount of null-coverage misses by side, checked against the stored summaries."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import coverage_tails as ct  # noqa: E402


def test_tally_counts_sides_spikes_rhos_and_clusters():
    triples = [("0", "0.0", dict(side=[0, -1, 0])), ("0", "0.5", dict(side=[1, 0, 0])), ("1", "0.0", dict(side=[0, 0, 0]))]
    t = ct.tally(triples)
    assert (t["total"], t["hits"], t["below"], t["above"]) == (9, 7, 1, 1)
    assert t["per_spike"] == [dict(below=0, above=1), dict(below=1, above=0), dict(below=0, above=0)]
    assert t["per_rho"] == {"0.0": dict(below=1, above=0), "0.5": dict(below=0, above=1)}
    assert (t["clusters"], t["clusters_with_a_miss"]) == (3, 2)


def test_check_rejects_a_disagreeing_summary():
    t = ct.tally([("0", "0.0", dict(side=[0, -1]))])
    ct.check("ok", t, dict(coverage_hits=1, coverage_total=2, n_below_band=1, n_above_band=0))
    with pytest.raises(AssertionError):
        ct.check("bad", t, dict(n_below_band=0, n_above_band=1))


def test_committed_records_recount_to_the_paper_figures():
    """Committed files only: the synthetic records are recounted from their stored sides; criterion (c),
    whose per-comparison sides are in the untracked full Stage 1 record, is read from the committed
    coverage_tails.json and checked against the tracked results/stage1/summary_160m.json."""
    c = {}
    for key, fname in (("gaussian_w0", "synthetic_validation_rho.json"), ("gaussian_w2", "synthetic_validation_rho_w2.json")):
        d = json.loads((ct.SYN / fname).read_text())
        c[key] = ct.tally(ct._cells_nested(d["runs"]))
        ct.check(key, c[key], d["summary"])
    for key, fname in (("parametric", "validate_heavy_tail.json"), ("resampled_pa_rank", "validate_resampled_null.json"),
                       ("resampled_true_rank", "validate_resampled_null_fixed_r.json")):
        d = json.loads((ct.SYN / fname).read_text())
        c[key] = {}
        for cond, runs in d["runs"].items():
            c[key][cond] = ct.tally(ct._cells_nested(runs))
            ct.check(f"{key}/{cond}", c[key][cond], d["summary"][cond])
    assert (c["gaussian_w0"]["hits"], c["gaussian_w0"]["total"]) == (84, 90)
    assert c["parametric"]["t5"]["hits"] == 80
    assert (c["resampled_true_rank"]["t3"]["hits"], c["resampled_true_rank"]["powerlaw"]["hits"]) == (31, 39)
    committed = json.loads(ct.OUT.read_text())["coverage"]
    for key in ("gaussian_w0", "gaussian_w2"):
        assert {k: committed[key][k] for k in ("hits", "below", "above")} == {k: c[key][k] for k in ("hits", "below", "above")}
    crit = committed["criterion_c_160m"]
    summary = json.loads((ROOT / "results" / "stage1" / "summary_160m.json").read_text())["regime_c"]
    assert set(crit) == set(summary)
    for typ, v in crit.items():
        ct.check(f"criterion_c/{typ}", v, summary[typ])
    hits = {k: v["hits"] for k, v in crit.items()}
    assert hits["mlp.dense_h_to_4h"] == 80 and hits["mlp.dense_4h_to_h"] == 79
    assert all(v["total"] == 90 and v["clusters"] == 15 for v in crit.values())


def test_main_refuses_to_overwrite(tmp_path):
    p = tmp_path / "coverage_tails.json"
    p.write_text("{}")
    with pytest.raises(SystemExit, match="refusing"):
        ct.main(out=p)

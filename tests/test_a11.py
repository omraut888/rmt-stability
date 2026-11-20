"""Amendment 11 code: cells and seeds, control matrices, labels and outcomes, x_hat, ECDF curves,
the fixed-retained-fraction statistic, and the rank table against the committed records."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import a11  # noqa: E402
from rmt.spiked import bbp_threshold  # noqa: E402


def test_cells_are_36_in_a_fixed_order_with_distinct_seeds():
    cs = a11.cells()
    assert len(cs) == 36 and [c["index"] for c in cs] == list(range(36))
    assert {(c["shape"], c["level"], c["family"]) for c in cs} == {
        (s, lv, f) for s in a11.SHAPES for lv in a11.RM_LEVELS for f in a11.FAMILIES}
    assert cs[0] == dict(index=0, shape="768x768", level="p10", family="S1")
    draws = {a11.rng_for(c, j).integers(0, 2 ** 62) for c in range(36) for j in range(3)}
    assert len(draws) == 108
    assert a11.rng_for(5, 7).standard_normal(3).tolist() == a11.rng_for(5, 7).standard_normal(3).tolist()


def test_rank_table_matches_the_committed_records():
    for s in a11.SHAPES:
        q = a11.rm_quantiles(s)
        for lv in a11.RM_LEVELS:
            assert round(q[lv], 3) == a11.RM_TABLE[s][lv], (s, lv)


def test_s1_strengths_span_the_bbp_threshold():
    beta = 0.25
    x = a11.strengths("S1", 30000, beta, np.random.default_rng(0)) / bbp_threshold(beta)
    assert x.min() >= 0.5 and x.max() <= 4.0
    assert abs(np.mean(x < 1) - 1 / 3) < 0.01


def test_s2_needs_xhat_and_resamples_it():
    with pytest.raises(ValueError):
        a11.strengths("S2", 5, 1.0, np.random.default_rng(0))
    x = a11.strengths("S2", 1000, 1.0, np.random.default_rng(0), xhat_over_xc=[2.0, 3.0])
    assert set(np.round(x, 9)) == {2.0, 3.0}


def test_control_matrix_has_the_planted_singular_values():
    rng = np.random.default_rng(1)
    m, n, x = 200, 800, np.array([6.0, 4.0, 3.0])
    Y = a11.control_matrix(m, n, x, rng)
    s = np.linalg.svd(Y, compute_uv=False)
    # far above the threshold, the top singular values sit near sqrt((x + 1/x)(x + beta/x))
    beta = m / n
    pred = np.sqrt((x + 1 / x) * (x + beta / x))
    assert np.allclose(s[:3], pred, rtol=0.05)
    assert s[3] < 1 + np.sqrt(beta) + 0.1


@pytest.mark.parametrize("k,n,lab", [(80, 100, "mostly pass"), (79, 100, "intermediate"), (20, 100, "mostly fail"),
                                     (21, 100, "intermediate"), (4, 5, "intermediate"), (0, 5, "mostly fail"),
                                     (50, 100, "intermediate")])
def test_labels(k, n, lab):
    assert a11.label(k, n) == lab


def test_wilson_matches_known_values():
    lo, hi = a11.wilson(80, 100)
    assert abs(lo - 0.7112) < 1e-3 and abs(hi - 0.8666) < 1e-3


def test_outcomes():
    allp = {(s, lv): "mostly pass" for s in a11.SHAPES for lv in a11.RM_LEVELS}
    assert a11.outcome(allp) == 1
    p90_fails = {**allp, **{(s, "p90"): "mostly fail" for s in a11.SHAPES}}
    assert a11.outcome(p90_fails) == 1  # outcome 1 needs p10 and p50 only
    four = {**allp, **{(s, "p50"): "mostly fail" for s in a11.SHAPES[:4]}}
    assert a11.outcome(four) == 2
    three = {**allp, **{(s, "p50"): "mostly fail" for s in a11.SHAPES[:3]}}
    assert a11.outcome(three) == 3
    one_p10 = {**allp, **{(a11.SHAPES[0], "p10"): "intermediate"}}
    assert a11.outcome(one_p10) == 3


def test_xhat_inverts_the_bbp_map():
    m, n = 400, 1600
    beta = m / n
    rng = np.random.default_rng(2)
    x = np.array([8.0, 5.0, 3.0])
    s = np.linalg.svd(a11.control_matrix(m, n, x, rng), compute_uv=False)
    xh = np.sort(a11.xhat_over_xc(s, m, n))[::-1] * bbp_threshold(beta)
    assert len(xh) >= 3 and np.allclose(xh[:3], x, rtol=0.08)


def test_ecdf_curves_near_zero_for_noise():
    m, n = 300, 1200
    s = np.linalg.svd(np.random.default_rng(3).standard_normal((m, n)) / np.sqrt(n), compute_uv=False)
    c = a11.ecdf_curves(s, m, n, 1.0, grid=200)
    assert np.nanmax(np.abs(c["bulk"])) < 0.06 and c["excluded_fraction"] < 0.02
    assert c["lambda_minus"] < c["lambda_plus"] < c["tau99"]


def test_fixed_fraction_ks_small_for_noise_and_large_for_a_shifted_bulk():
    m, n = 300, 1200
    rng = np.random.default_rng(4)
    s = np.linalg.svd(rng.standard_normal((m, n)) / np.sqrt(n), compute_uv=False)
    ks, ratio = a11.ff_ks(s, m, n, 0.8)
    assert ks < 0.06 and 0.9 < ratio < 1.1
    # a heavy-tailed matrix does not fit any truncated MP well
    s_t = np.linalg.svd(rng.standard_t(2.5, (m, n)) / np.sqrt(n), compute_uv=False)
    assert a11.ff_ks(s_t, m, n, 0.8)[0] > ks


def test_control_refuses_s2_without_committed_xhat(tmp_path):
    with pytest.raises(SystemExit, match="xhat"):
        a11.load_xhat("768x768", committed=tmp_path)


def test_run_cell_small(tmp_path, monkeypatch):
    # a 2-replicate run of cell 0 (768 x 768, S1) writes a complete, resumable record
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(a11, "COMMITTED", ROOT / "results" / "extension")
    res = a11.run_cell(0, out, reps=2, log=lambda *a: None)
    assert res["rank"] == round(0.080 * 768) and len(res["matrices"]) == 2
    assert json.loads((out / "a11_control_cell00.json").read_text())["matrices"][1]["rep"] == 1
    with pytest.raises(SystemExit, match="refusing"):
        a11.run_cell(0, out, reps=2, log=lambda *a: None)


def _labels(value):
    return {(s, lv): value for s in a11.SHAPES for lv in a11.RM_LEVELS}


def test_a13_tie_break_takes_the_more_conservative_family():
    passing, failing = _labels("mostly pass"), _labels("mostly fail")
    # S1 says the claim stands (1), S2 that it is narrowed (2): S2 fails more and decides
    d = a11.decide({"S1": 1, "S2": 2}, {"S1": passing, "S2": failing})
    assert d["outcome"] == 2 and d["decided_by"] == "S2" and set(d["cells"].values()) == {"mostly fail"}
    # the reverse: S1 fails more and decides, even though A11.1 would have let S2 decide
    d = a11.decide({"S1": 2, "S2": 1}, {"S1": failing, "S2": passing})
    assert d["outcome"] == 2 and d["decided_by"] == "S1"
    # intermediate beats "claim stands"
    assert a11.decide({"S1": 1, "S2": 3}, {"S1": passing, "S2": passing})["outcome"] == 3
    assert a11.decide({"S1": 3, "S2": 3}, {"S1": passing, "S2": passing})["decided_by"] == "S1 and S2 agree"
    assert a11.decide({"S1": 1, "S2": None}, {"S1": passing, "S2": {}})["outcome"] is None


def test_a13_cells_take_the_more_failing_label():
    s1 = _labels("mostly pass")
    s2 = dict(s1)
    s2[(a11.SHAPES[0], "p50")] = "intermediate"
    s1[(a11.SHAPES[1], "p90")] = "mostly fail"
    d = a11.decide({"S1": 3, "S2": 3}, {"S1": s1, "S2": s2})
    assert d["cells"][(a11.SHAPES[0], "p50")] == "intermediate"
    assert d["cells"][(a11.SHAPES[1], "p90")] == "mostly fail"
    assert d["cells"][(a11.SHAPES[2], "p10")] == "mostly pass"


# ---------- A11.1 secondary (best-case comparison) ----------

EXT = ROOT / "results" / "extension"


@pytest.mark.parametrize("shape", a11.SHAPES)
def test_trained_best_rows_are_the_trained_rows(shape):
    rows = a11.trained_best_rows(shape, committed=EXT)
    assert [(r[0], r[1]) for r in rows] == a11.trained_rows(shape, committed=EXT)
    assert all(r[3] == (r[2] <= 1) for r in rows)  # pass flag agrees with best_ks / threshold


def _fake_cells(folder, obs_frac):
    # 36 cells of 4 matrices; best_ks / threshold = 0.5, 1.5, 0.8, 2.0; TW99 count = obs_frac[family] * r
    for c in a11.cells():
        m, _ = a11.mn(c["shape"])
        r = int(round(a11.RM_TABLE[c["shape"]][c["level"]] * m))
        mats = [dict(best_ks=v, pass_a_best=v <= 1, r_tw99=int(round(obs_frac[c["family"]] * r)), planted_r=r)
                for v in (0.5, 1.5, 0.8, 2.0)]
        (folder / f"a11_control_cell{c['index']:02d}.json").write_text(
            json.dumps(dict(cell=c, rank=r, thresholds=dict(ks_q99=1.0), matrices=mats)))


def test_control_secondary_on_fake_cells(tmp_path, monkeypatch):
    cells_dir, out, empty = tmp_path / "cells", tmp_path / "out", tmp_path / "empty"
    for d in (cells_dir, out, empty):
        d.mkdir()
    _fake_cells(cells_dir, dict(S1=0.5, S2=0.75))
    monkeypatch.setattr(a11.outputs, "COMMITTED_DIR", empty)
    res = a11.control_secondary(cells_dir, out, committed=EXT)
    cell = res["cells"]["768x768/p10/S1"]
    assert cell["pass_a_best"]["k"] == 2 and cell["pass_a_best"]["label"] == "intermediate"
    assert cell["best_ks_over_threshold"]["median"] == pytest.approx(1.15)
    lo, hi = res["planted_vs_observed"]["per_cell_median_range"]["S2"]
    assert 0.7 < lo <= hi < 0.8
    assert "(S1)" in res["planted_vs_observed"]["caveat"] and "more signal rank" in res["planted_vs_observed"]["caveat"]
    # bands are those of control-summary: same sizes and r/m ranges
    summ = json.loads((EXT / "a11_control_summary.json").read_text())["trained"]
    for s in a11.SHAPES:
        for lv in a11.RM_LEVELS:
            t = res["trained"][s][lv]
            assert (t["n"], t["rm_range"]) == (summ[s][lv]["n"], summ[s][lv]["rm_range"])
            assert t["trained_median_over_control_median"]["S1"] == pytest.approx(
                t["best_ks_over_threshold"]["median"] / 1.15)
    with pytest.raises(SystemExit, match="refusing"):
        a11.control_secondary(cells_dir, out, committed=EXT)


# ---------- A15: re-simulated controls (structure only; no values are inspected) ----------

def _quiet(*a, **k):
    pass


def test_curve_summary_locations_and_signs():
    c = dict(x=[0.0, 1.0, 2.0, 3.0, 4.0], bulk=[0.0, 0.03, -0.01, -0.02, 0.0], lambda_plus=4.0,
             excluded_fraction=0.1, sigma_ratio=1.0)
    s = a11.curve_summary(c)
    assert (s["max_pos"], s["max_pos_at"], s["max_neg"], s["max_neg_at"], s["sup"]) == (0.03, 0.25, -0.02, 0.75, 0.03)


def test_identity_mismatches():
    rec = dict(n_bulk=700, r_tw99=30, r_at_best=40, pass_a=False, pass_a_best=True, pass_b=True,
               bulk_ks=0.02, best_ks=0.004, sigma_ratio=0.95)
    assert a11.identity_mismatches(rec, dict(rec)) == []
    assert a11.identity_mismatches(rec, {**rec, "bulk_ks": 0.02 * (1 + 1e-7)}) == []
    assert a11.identity_mismatches(rec, {**rec, "bulk_ks": 0.021, "r_tw99": 31}) == ["r_tw99", "bulk_ks"]


def test_control_desc_structure_and_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(a11.outputs, "COMMITTED_DIR", tmp_path / "none")
    res = a11.run_control_desc(0, tmp_path, reps=1, committed=EXT, log=_quiet)
    row = res["replicates"][0]
    assert res["n_identity_ok"] == 1 and res["representative_rep"] == 0 and row["identity_ok"]
    assert set(row["curves"]) == {"sigma_hat", "best_case"}
    assert set(row["ff"]) == {str(f) for f in a11.FF_FRACTIONS}
    assert set(row["sigma_hat"]) == {"max_pos", "max_pos_at", "max_neg", "max_neg_at", "sup", "excluded_fraction", "sigma_ratio"}
    assert not (tmp_path / "a11_control_desc_cell00.partial.json").exists()
    with pytest.raises(SystemExit, match="refusing"):
        a11.run_control_desc(0, tmp_path, reps=1, committed=EXT, log=_quiet)


def test_control_desc_rejects_a_replicate_that_differs_from_its_record(tmp_path, monkeypatch):
    fake = tmp_path / "committed"
    fake.mkdir()
    d = json.loads((EXT / "a11_control_cell00.json").read_text())
    d["matrices"][0]["bulk_ks"] *= 1.01
    (fake / "a11_control_cell00.json").write_text(json.dumps(d))
    (fake / "a11_ff_thresholds_768x768.json").write_text((EXT / "a11_ff_thresholds_768x768.json").read_text())
    monkeypatch.setattr(a11.outputs, "COMMITTED_DIR", tmp_path / "none")
    res = a11.run_control_desc(0, tmp_path, reps=1, committed=fake, log=_quiet)
    row = res["replicates"][0]
    assert not row["identity_ok"] and row["mismatched"] == ["bulk_ks"] and "ff" not in row and "curves" not in row
    assert res["n_identity_ok"] == 0 and res["representative_rep"] is None

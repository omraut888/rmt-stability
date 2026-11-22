"""a17: targets, tuning rule, outcome rule, band membership and one small simulated control."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import a11  # noqa: E402
import a17  # noqa: E402


def test_targets_reproduce_the_amendment_table():
    got = a17.check_targets()
    assert set(got) == set(a11.SHAPES)


def test_band_members_match_the_committed_bands():
    summ = json.loads((ROOT / "results/extension/a11_control_summary.json").read_text())["trained"]
    total = 0
    for s in a11.SHAPES:
        mem = a17.band_members(s)
        for lv in a11.RM_LEVELS:
            assert len(mem[lv]) == summ[s][lv]["n"]
            total += len(mem[lv])
        keys = [k for v in mem.values() for k in v]
        assert len(keys) == len(set(keys))
    assert total == 1056


def test_trained_keys_use_the_band_key_format():
    keys = {k for s in a11.SHAPES for v in a17.band_members(s).values() for k in v}
    assert a17.trained_key("160m", "step72000", "Q/0") in keys
    assert a17.trained_key("12b", "step143000", "mlp.dense_4h_to_h/35") in keys


def test_planted_rank_is_capped():
    assert a17.planted_rank(2.0, 0.1, 768) == round(0.2 * 768)
    assert a17.planted_rank(5.0, 0.2, 768) == math.floor(0.75 * 768)


def test_tune_picks_the_grid_point_nearest_the_target():
    m, t = 2048, 0.1
    calls = []
    def ev(k, r):  # detected fraction half the planted fraction (an S1-like ratio)
        calls.append(k)
        return 0.5 * r / m
    d, pts = a17.tune(ev, t, m)
    assert d["status"] == "matched" and d["k"] == a17.C_GRID.index(2.0) and d["reason"] == "grid point"
    assert calls == list(range(len(a17.C_GRID)))


def test_tune_interpolates_once_between_bracketing_points():
    m, t = 2048, 0.1
    def ev(k, r):  # a step in the detected fraction: no grid point within 10%, the interpolated rank on target
        if k == a17.K_INTERP:
            return 0.1
        return 0.07 if k <= 3 else 0.13
    d, pts = a17.tune(ev, t, m)
    assert d["reason"] == "interpolated" and d["status"] == "matched" and pts[-1][0] == a17.K_INTERP
    r3, r4 = a17.planted_rank(a17.C_GRID[3], t, m), a17.planted_rank(a17.C_GRID[4], t, m)
    assert r3 < d["rank"] < r4


def test_tune_unmatched_when_interpolation_misses():
    m, t = 2048, 0.1
    d, pts = a17.tune(lambda k, r: 0.07 if (k <= 3 or k == a17.K_INTERP) else 0.13, t, m)
    assert d["status"] == "unmatched" and d["reason"] == "interpolated rank outside tolerance"


def test_tune_extends_the_grid_once_when_every_point_is_short():
    m, t = 2048, 0.1
    seen = []
    def ev(k, r):
        seen.append(k)
        return 0.24 * r / m  # 3.5 x 0.24 = 0.84 of the target; 4.0 x 0.24 = 0.96 is within 10%
    d, pts = a17.tune(ev, t, m)
    assert 9 in seen and d["status"] == "matched" and d["k"] == 9


def test_tune_reports_unmatched_when_nothing_brackets():
    m, t = 2048, 0.1
    d, pts = a17.tune(lambda k, r: 0.01, t, m)
    assert d["status"] == "unmatched" and d["rank"] is None


def test_outcome_rule():
    sep = dict(separated=True)
    nos = dict(separated=False)
    def shape(*bands):
        return a17.shape_result(dict(zip(a11.RM_LEVELS, bands)))
    assert shape(sep, sep, None) == dict(counted=True, n_counted_bands=2, separated=True)
    assert shape(sep, None, None)["counted"] is False
    assert shape(sep, nos, sep)["separated"] is False
    six = lambda xs: {s: x for s, x in zip(a11.SHAPES, xs)}
    S, N, U = shape(sep, sep, sep), shape(nos, nos, nos), shape(None, None, sep)
    assert a17.outcome(six([S] * 6)) == "A"
    assert a17.outcome(six([S, S, N, N, N, N])) == "B"
    assert a17.outcome(six([S, S, S, N, N, N])) == "C"
    assert a17.outcome(six([S, S, S, U, U, U])) == "undetermined"
    assert a17.outcome(six([S, S, S, S, U, U])) == "A"


def test_band_result_uses_the_trained_median_and_the_control_minimum():
    b = a17.band_result([0.1, 0.2, 0.5], [0.3, 0.4, 0.6])
    assert b["separated"] and b["control_min"] == 0.3 and abs(b["frac_below_control_min"] - 2 / 3) < 1e-12
    assert not a17.band_result([0.35, 0.4], [0.3, 0.5])["separated"]


def test_small_control_and_true_sigma():
    m, n = 64, 256
    th = dict(ks_q99=0.05, ipr_q99=4.0)
    rec, s = a17.simulate("S1", 5, m, n, None, th, a17.conf_seed(0, 0))
    assert 0 <= rec["r_tw99"] <= m and len(s) == m
    rng = np.random.default_rng(0)
    z = rng.standard_normal((512, 2048)) / np.sqrt(2048)
    sz = np.linalg.svd(z, compute_uv=False)
    assert abs(a17.true_sigma_ratio(sz, 512, 2048) - 1) < 0.02


def test_seeds_differ_from_a11():
    a = a17.sweep_seed(0, 0, 0).standard_normal(4)
    b = a11.rng_for(0, 0).standard_normal(4)
    c = a17.conf_seed(0, 0).standard_normal(4)
    assert not np.allclose(a, b) and not np.allclose(a, c)

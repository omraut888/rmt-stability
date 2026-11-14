"""The exact iid floor of the bottom-40 windowed overlap, and the recomputed trap ratios."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import trap_exact_floor as tef  # noqa: E402
from rmt.overlap import iid_floor, squared_overlaps, windowed_overlap  # noqa: E402


def test_floor_is_4_925_over_m_for_40_directions_and_w_2():
    for m in (512, 768, 1024):
        assert abs(iid_floor(m, 40, 2) * m - 4.925) < 1e-12
    assert abs(iid_floor(500, 40, 0) * 500 - 1.0) < 1e-12  # no window: no truncation


def test_floor_is_the_expected_overlap_of_random_bases():
    m, rng = 120, np.random.default_rng(0)
    vals = []
    for _ in range(300):
        Ua = np.linalg.qr(rng.standard_normal((m, m)))[0]
        Ub = np.linalg.qr(rng.standard_normal((m, m)))[0]
        O = squared_overlaps(Ua, Ub)
        vals.append(np.mean([windowed_overlap(O, i, 2) for i in range(m - 40, m)]))
    assert abs(np.mean(vals) / iid_floor(m, 40, 2) - 1) < 0.02


def test_recomputed_ratios_scale_the_committed_ones_by_5_over_4_925():
    legacy = json.loads(tef.REAL.read_text())["models"]["160m"]["matrices"]
    new = tef.real()["models"]["160m"]["matrices"]
    for k, c in legacy.items():
        assert abs(new[k]["obs_over_floor"] / c["obs_over_floor"] - 5 / 4.925) < 1e-12
    syn = tef.synthetic()
    assert abs(syn["floor"] * syn["m"] - 4.925) < 1e-12 and not any(
        v["any_obs_above_own_null_hi"] for v in syn["by_rho"].values())

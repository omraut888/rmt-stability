"""h5_aa_diagnostic.py and h5_draw_level.py on synthetic per-window NLL files; no model or eval data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_h5 as A  # noqa: E402
import h5_aa_diagnostic as AA  # noqa: E402
import h5_draw_level as DL  # noqa: E402


def make_run(root, model, ckpt, draw_offset, seed, shift=None):
    """6 one-layer units; draw j of every intervention is shifted by draw_offset[j] (seed effects)."""
    out = root / model / ckpt
    out.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    base = 3 + rng.normal(0, 0.3, 200)
    np.save(out / "baseline.npy", base)
    shift = shift or {}
    for t in A.TYPES:
        for (x, j), f in A.unit_files(out, t, 0).items():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, base + shift.get(x, 0.0) + draw_offset[j] + rng.normal(0, 0.01, 200))
    (out / "manifest.json").write_text(json.dumps(dict(design=dict(draws=3, n_layers=1), device="cpu")))


@pytest.fixture
def one_layer(monkeypatch):
    monkeypatch.setattr(A, "REGISTERED_LAYERS", {"70m": 1, "160m": 1, "410m": 1})


def test_aa_is_null_without_draw_effects(tmp_path, one_layer):
    make_run(tmp_path, "70m", "step0", [0, 0, 0], seed=1)
    r = AA.diagnose(tmp_path, "70m", "step0")
    assert r["pooled"]["frac_bh"] <= 0.05 and not r["anticonservative"]


def test_aa_flags_draw_to_draw_offsets(tmp_path, one_layer):
    make_run(tmp_path, "70m", "step0", [0, 0.01, -0.01], seed=2)  # seed effects the window bootstrap ignores
    r = AA.diagnose(tmp_path, "70m", "step0")
    assert r["anticonservative"] and r["pooled"]["frac_bh"] == pytest.approx(0.5)  # one direction of each pair


def test_draw_level_statistics(tmp_path, one_layer):
    make_run(tmp_path, "160m", "step0", [0, 0, 0], seed=3)
    run = A.load_run(tmp_path, "160m", "step0")
    u = DL.unit_draw_stats(run["base"], run["units"]["Q", 0])
    d = (run["units"]["Q", 0]["bulk"] - run["units"]["Q", 0]["subspace"]).mean(axis=1)
    assert u["D"]["d"] == pytest.approx(d.tolist())
    assert u["D"]["t"] == pytest.approx(d.mean() / (d.std(ddof=1) / np.sqrt(3)))
    assert u["D"]["mean"] == pytest.approx(A.unit_stats(run["base"], run["units"]["Q", 0], A.boot_index(200))["D_mean"])


def test_draw_level_never_loads_70m_trained():
    assert ("70m", "step143000") not in DL.SCOPE

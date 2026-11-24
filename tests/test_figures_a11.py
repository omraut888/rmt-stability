"""Figure scripts for A11: the control figure reads the same cells and the same trained bands as a11.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "figures"), str(ROOT / "scripts"), str(ROOT / "src")]

import a11  # noqa: E402
import a11_control as F  # noqa: E402
import style as S  # noqa: E402

EXT = ROOT / "results" / "extension"


def test_cell_index_matches_a11():
    for c in a11.cells():
        assert F.cell_index(c["shape"], c["level"], c["family"]) == c["index"]
    assert F.SHAPES == a11.SHAPES and F.SHAPE_SOURCE == a11.SHAPE_SOURCE


def test_trained_rows_match_a11_and_bands_match_the_summary():
    for s in F.SHAPES:
        assert [(r[0], r[1]) for r in F.trained(s)] == a11.trained_rows(s, committed=EXT)
    F.check_bands({s: F.trained_bands(s) for s in F.SHAPES}, S.load("extension/a11_control_summary.json"))


def test_control_values_are_the_cell_records():
    hat, best = F.control("768x768", "p10", "S1")
    assert len(hat) == 100 and (hat > 1).all()  # all 3,600 controls fail gate (a) (A14.1)


# ---------- ecdf.py ----------

import json  # noqa: E402

import pytest  # noqa: E402

import ecdf as E  # noqa: E402


def test_ecdf_cell_index_and_band_for():
    for c in a11.cells():
        assert E.cell_index(c["shape"], c["level"], c["family"]) == c["index"]
    bands = {"p10": dict(rm_range=[0.0, 0.1]), "p50": dict(rm_range=[0.1, 0.2]), "p90": dict(rm_range=[0.21, 0.3])}
    assert [E.band_for(v, bands) for v in (0.05, 0.15, 0.25, 0.205, 0.5)] == ["p10", "p50", "p90", "p50", "p90"]


def _fake_loader(tmp_path, with_controls):
    """Loader that serves a small a17_curves.json (or none), with the 768x768 p90 S1 cell unmatched."""
    curve = dict(x=[0.0, 1.0, 2.0], bulk=[0.0, 0.01, 0.0], lambda_plus=2.0, excluded_fraction=0.1, sigma_ratio=1.0)
    real = S.load("extension/a11_control_summary.json")["trained"]

    def load(rel):
        if rel == "extension/a17_curves.json":
            if not with_controls:
                raise FileNotFoundError(rel)
            return json.loads((tmp_path / rel).read_text())
        return S.load(rel)
    if with_controls:
        (tmp_path / "extension").mkdir(parents=True, exist_ok=True)
        cells = {str(c["index"]): (dict(cell=c, status="unmatched") if c["index"] == 4 else
                                   dict(cell=c, status="matched", curves=dict(sigma_hat=curve, best_case=curve)))
                 for c in a11.cells()}
        bands = {}
        for m in E.MODELS:
            for t, (k, shape, _, cv) in E.trained(m).items():
                bands[f"{m}/step143000/{k}"] = dict(
                    shape=shape, band=E.band_for(cv["step143000"]["sigma_hat"]["excluded_fraction"], real[shape]))
        (tmp_path / "extension/a17_curves.json").write_text(json.dumps(dict(cells=cells, figure_bands=bands)))
    return load


def test_ecdf_pairs_use_the_a17_band_and_mark_unmatched_cells(tmp_path):
    rows = E.pairs("sigma_hat", _fake_loader(tmp_path, True))
    rec = json.loads((tmp_path / "extension/a17_curves.json").read_text())
    assert len(rows) == 18
    for m, t, c, lv, cc in rows:
        key, shape = E.trained(m)[t][0], E.trained(m)[t][1]
        assert lv == rec["figure_bands"][f"{m}/step143000/{key}"]["band"]
        assert cc["S2"] is not None
        assert (cc["S1"] is None) == (shape == "768x768" and lv == "p90")


def test_ecdf_committed_curves_record_bands():
    """The committed record places the 160M Q and K representatives in the uncounted 768x768 p90 band."""
    rec = S.load("extension/a17_curves.json")
    assert rec["mismatches"] == [] and rec["cells"]["4"]["status"] == "unmatched"
    p90 = sorted(k for k, v in rec["figure_bands"].items() if v["shape"] == "768x768" and v["band"] == "p90")
    assert p90 == ["160m/step143000/K/7", "160m/step143000/Q/6"]


def test_ecdf_refuses_without_a17_curves(tmp_path):
    with pytest.raises(SystemExit, match="a17_curves.json missing"):
        E.trained_vs_control("sigma_hat", "unused.pdf", _fake_loader(tmp_path, False))

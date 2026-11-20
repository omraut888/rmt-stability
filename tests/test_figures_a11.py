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
    curve = dict(x=[0.0, 1.0, 2.0], bulk=[0.0, 0.01, 0.0], lambda_plus=2.0, excluded_fraction=0.1, sigma_ratio=1.0)

    def load(rel):
        p = tmp_path / rel
        if p.exists():
            return json.loads(p.read_text())
        if rel.startswith("extension/a11_control_desc_cell"):
            raise FileNotFoundError(rel)
        return S.load(rel)
    if with_controls:
        (tmp_path / "extension").mkdir(parents=True, exist_ok=True)
        for c in a11.cells():
            d = dict(cell=c, representative_rep=3,
                     replicates=[dict(rep=3, curves=dict(sigma_hat=curve, best_case=curve))])
            (tmp_path / f"extension/a11_control_desc_cell{c['index']:02d}.json").write_text(json.dumps(d))
    return load


def test_ecdf_pairs_match_each_trained_matrix_to_its_shape_and_band(tmp_path):
    rows = E.pairs("sigma_hat", _fake_loader(tmp_path, True))
    assert len(rows) == 18 and all(set(cc) == {"S1", "S2"} and cc["S1"] is not None for *_, cc in rows)
    bands = S.load("extension/a11_control_summary.json")["trained"]
    for m, t, c, lv, _ in rows:
        shape = E.trained(m)[t][1]
        assert lv == E.band_for(c["excluded_fraction"], bands[shape])


def test_ecdf_refuses_without_a15_records(tmp_path):
    with pytest.raises(SystemExit, match="A15 control records missing"):
        E.trained_vs_control("sigma_hat", "unused.pdf", _fake_loader(tmp_path, False))

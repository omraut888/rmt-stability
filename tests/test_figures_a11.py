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

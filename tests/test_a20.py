import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import a20  # noqa: E402

REC = Path(__file__).resolve().parents[1] / "results" / "extension" / "a20_descriptive.json"


def test_counts_zero_eps_and_location():
    c = a20.counts([0.0, 0.0005, 0.002, 0.0], [0.0, 0.3, 0.4, 0.0], eps=0.001)
    assert c == dict(n=4, amp_zero=2, amp_le_eps=3, loc_zero=2, loc_zero_with_positive_amp=0)


def test_tolerance_matches_a17_rule():
    assert a20.tolerance(0.10, 0.109)["within"] and not a20.tolerance(0.10, 0.111)["within"]
    assert a20.tolerance(0.10, 0.09)["relative"] == pytest.approx(-0.1)


def test_compare_is_the_a17_band_rule():
    b = a20.compare([0.1, 0.2, 0.3], [0.25, 0.5])
    assert b["separated"] and b["control_min"] == 0.25 and b["frac_below_control_min"] == pytest.approx(2 / 3)
    assert a20.compare([0.1], []) is None


def test_dist():
    d = a20.dist([1, 2, 3, 4])
    assert d["median"] == 2.5 and d["n"] == 4 and d["p10"] == pytest.approx(np.percentile([1, 2, 3, 4], 10))


def test_committed_record_reproduces_a17_and_is_consistent():
    rec = json.loads(REC.read_text())
    assert rec["checks"] == [] and rec["eps"] == 0.001
    assert rec["bands"]["768x768/p90"] is None
    for key, b in rec["bands"].items():
        if b is None:
            continue
        for sc in a20.SCALES:
            i = b["i"][sc]
            fam = i["families"]
            assert sum(f["counts"]["n"] for f in fam.values()) == i["comparison"]["n_controls"] == 200
            assert i["n_controls_excluded"] == sum(f["counts"]["amp_le_eps"] for f in fam.values())
            for f in fam.values():  # the curve is 0 at lambda = 0, so location 0 means no positive excess
                assert f["counts"]["loc_zero_with_positive_amp"] == 0
                assert f["counts"]["amp_zero"] <= f["counts"]["amp_le_eps"]
    assert rec["shapes"]["sigma_hat"]["descriptive_outcome"] == "A"
    assert rec["shapes"]["best_case"]["descriptive_outcome"] == "C"

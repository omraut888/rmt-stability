import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import a17_verify as v  # noqa: E402

RECORD = Path(__file__).resolve().parents[1] / "results" / "extension" / "a17_verify.json"


def test_band_stats_pools_families_and_names_the_minimum():
    b = v.band_stats([0.1, 0.2, 0.3], {"S1": [0.5, 0.6, 0.7], "S2": [0.0, 0.4, 0.9]})
    assert b["control_min"] == 0.0 and b["control_min_family"] == "S2"
    assert b["n_controls"] == 6 and b["trained_median"] == 0.2
    assert not b["separated"] and b["frac_below_control_min"] == 0.0
    assert b["families"]["S1"]["min"] == 0.5 and b["families"]["S2"]["n_at_zero"] == 1
    assert b["families"]["S1"]["p5"] == pytest.approx(np.percentile([0.5, 0.6, 0.7], 5))


def test_band_stats_separated_when_trained_median_below_pooled_minimum():
    b = v.band_stats([0.1, 0.2, 0.9], {"S1": [0.3, 0.4], "S2": [0.35, 0.5]})
    assert b["separated"] and b["frac_below_control_min"] == pytest.approx(2 / 3)
    assert b["control_min_family"] == "S1"


@pytest.mark.parametrize("seps, counted, expected", [
    ([True] * 6, [True] * 6, "A"), ([True, True] + [False] * 4, [True] * 6, "B"),
    ([True] * 3 + [False] * 3, [True] * 6, "C"), ([True] * 6, [True] * 3 + [False] * 3, "undetermined")])
def test_outcome_of(seps, counted, expected):
    shapes = {i: dict(counted=c, separated=s and c) for i, (s, c) in enumerate(zip(seps, counted))}
    assert v.outcome_of(shapes)[0] == expected


def test_committed_record_family_fields_are_consistent():
    rec = json.loads(RECORD.read_text())
    assert rec["problems"] == []
    for sc in v.SCALES:
        for s, shape in rec["scales"][sc]["shapes"].items():
            for lv, b in shape["bands"].items():
                if b is None:
                    continue
                fam = b["families"]
                assert b["control_min"] == min(f["min"] for f in fam.values())
                assert fam[b["control_min_family"]]["min"] == b["control_min"]
                assert sum(f["n"] for f in fam.values()) == b["n_controls"] == 200

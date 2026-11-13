"""A9.9: the restart median uses Q, K, V and mlp.dense_h_to_4h only; A9.11.2: the two-condition rule."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import restart_rule as rr  # noqa: E402
import step0_extension as s0  # noqa: E402
from pythia import TYPES  # noqa: E402


def cos(n_layers, restart_value, other_value, embed):
    c = {f"{t}/{i}": (restart_value if t in rr.RESTART_TYPES else other_value) for t in TYPES for i in range(n_layers)}
    c[rr.EMBED] = embed
    return c


def test_matrix_set_counts():
    for model, layers in {"1b": 16, "1.4b": 24, "2.8b": 32, "6.9b": 32, "12b": 36}.items():
        keys = rr.restart_matrices(cos(layers, 0, 0, 0))
        assert len(keys) == 4 * layers and rr.EMBED not in keys
        assert not any(k.startswith(("attention.dense/", "mlp.dense_4h_to_h/")) for k in keys)
    assert rr.EMBED == s0.EMBED


def test_output_projections_and_embed_in_do_not_count():
    r = rr.restart_check(cos(16, 0.2, 0.99, 0.99), 16)
    assert r["median"] == 0.2 and not r["above_threshold"] and r["embed_in_cosine"] == 0.99 and r["n"] == 64
    r = rr.restart_check(cos(16, 0.95, 0.1, 0.1), 16)
    assert r["above_threshold"] and r["median"] == 0.95
    assert not rr.restart_check(cos(16, 0.9, 0, 0), 16)["above_threshold"]  # above 0.9, not at it
    assert "restart" not in r  # the decision needs the previous checkpoint too (A9.11.2)


# ---- A9.11.2: above 0.9 and more than 0.05 above the previous analysed checkpoint ----

def test_previous_checkpoints():
    assert rr.PREVIOUS == {"step1000": "step512", "step72000": "step36000", "step143000": "step72000"}
    assert set(rr.COSINE_REVS) == set(rr.PREVIOUS) | set(rr.PREVIOUS.values())
    assert (rr.RESTART_COSINE, rr.JUMP) == (0.9, 0.05)


@pytest.mark.parametrize("before, after", [(0.19, 0.975), (0.16, 0.996)])
def test_a6_1_polypythia_restarts_are_flagged(before, after):
    # A6.1: 410M seed 3, step75000 -> step76000 (0.19 -> 0.975); seed 4, step122000 -> step123000 (0.16 -> 0.996)
    d = rr.is_restart(after, before)
    assert d["restart"] and d["condition_i"] and d["condition_ii"]


def test_stage1_trajectories_are_never_flagged():
    rec = json.loads((ROOT / "results" / "extension" / "restart_rule_stage1_check.json").read_text())
    for model, revs in rec["models"].items():
        med = {r: v["median"] for r, v in revs.items()}
        assert med["step1000"] > 0.9  # what the A9.7 (v) wording flagged
        for cur, prev in (("step72000", "step36000"), ("step143000", "step72000"), ("step8000", "step1000"),
                          ("step36000", "step8000")):
            assert not rr.is_restart(med[cur], med[prev])["restart"], (model, cur)
        # step512 is not cached for these models; against step0 itself (median 1.0) step1000 is not a rise either
        assert not rr.is_restart(med["step1000"], 1.0)["restart"]


def test_warmup_step1000_below_step512_is_not_flagged():
    d = rr.is_restart(0.97, 0.98)
    assert d["condition_i"] and not d["condition_ii"] and not d["restart"]


@pytest.mark.parametrize("median, previous, restart", [
    (0.9, 0.1, False),       # exactly 0.9: not above it
    (0.9000001, 0.1, True),  # just above
    (0.95, 0.9, False),      # exactly 0.05 above: not more than 0.05
    (1.0, 0.95, False),      # exactly 0.05 in decimal (0.050000000000000044 in floating point)
    (0.98, 0.93, False),
    (0.96, 0.9099, True),    # 0.0501 above
    (0.99, 0.94, False),
    (0.85, 0.1, False),      # a jump, but not above 0.9
])
def test_boundaries(median, previous, restart):
    assert rr.is_restart(median, previous)["restart"] is restart


def test_missing_matrices_refused():
    c = cos(16, 0.5, 0.5, 0.5)
    del c["Q/3"]
    with pytest.raises(ValueError):
        rr.restart_check(c, 16)


def test_sketch_cosine():
    assert rr.sketch_cosine([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert rr.sketch_cosine([1, 0], [0, 1]) == 0.0

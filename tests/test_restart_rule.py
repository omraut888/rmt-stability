"""A9.9: the restart median uses Q, K, V and mlp.dense_h_to_4h only; embed_in is descriptive."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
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
    assert r["median"] == 0.2 and not r["restart"] and r["embed_in_cosine"] == 0.99 and r["n"] == 64
    r = rr.restart_check(cos(16, 0.95, 0.1, 0.1), 16)
    assert r["restart"] and r["median"] == 0.95
    assert not rr.restart_check(cos(16, 0.9, 0, 0), 16)["restart"]  # above 0.9, not at it


def test_missing_matrices_refused():
    c = cos(16, 0.5, 0.5, 0.5)
    del c["Q/3"]
    with pytest.raises(ValueError):
        rr.restart_check(c, 16)


def test_sketch_cosine():
    assert rr.sketch_cosine([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert rr.sketch_cosine([1, 0], [0, 1]) == 0.0

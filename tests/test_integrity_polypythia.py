"""Distance and summary helpers of the PolyPythia integrity check; no network."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from integrity_polypythia import compare, summarize  # noqa: E402


def test_compare_detects_a_restart_from_init():
    rng = np.random.default_rng(0)
    init = {k: rng.standard_normal((8, 16)).astype(np.float16) for k in ("Q/0", "attention.dense/0")}
    trained = {k: (v + 3 * rng.standard_normal(v.shape)).astype(np.float16) for k, v in init.items()}
    restarted = {k: (v + 0.01 * rng.standard_normal(v.shape)).astype(np.float16) for k, v in init.items()}
    c = compare(dict(step0=init, before=trained, after=restarted))
    q = c["Q/0"]
    assert q["rel_frob"]["after|step0"] < 0.05 < q["rel_frob"]["before|step0"]
    assert q["cosine"]["after|step0"] > 0.99 and q["cosine"]["after|before"] == pytest.approx(q["cosine"]["before|after"])
    a, b = init["Q/0"].astype(np.float64), trained["Q/0"].astype(np.float64)
    assert q["rel_frob"]["step0|before"] == pytest.approx(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_summarize_splits_output_projections():
    rng = np.random.default_rng(1)
    m = {lab: {k: rng.standard_normal((4, 4)).astype(np.float16) for k in ("Q/0", "K/0", "attention.dense/0")}
         for lab in ("x", "y")}
    s = summarize(compare(m))
    assert s["other"]["rel_frob"]["x|y"]["n"] == 2 and s["output_proj"]["cosine"]["y|x"]["n"] == 1

"""extension_stats.matrix_record equals the A9.4 code (format_check.matrix_record) and the A9.3 code exactly."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extension_stats as es  # noqa: E402
import format_check as fc  # noqa: E402
import step0_extension as s0  # noqa: E402

TH = dict(ks_q99=0.02, ipr_q99=4.0)


@pytest.mark.parametrize("m, n, transposed, spike", [(64, 64, False, 0), (64, 256, True, 0), (96, 384, False, 8.0),
                                                     (128, 128, True, 3.0)])
def test_equals_the_a94_and_a93_code(m, n, transposed, spike):
    rng = np.random.default_rng(m + n)
    W = rng.standard_normal((n, m)).T if transposed else rng.standard_normal((m, n))
    if spike:
        W = W + spike * np.sqrt(n) * np.outer(rng.standard_normal(m), rng.standard_normal(n)) / np.sqrt(m * n)
    a, sa = fc.matrix_record(W, TH)
    b, sb = es.matrix_record(W, TH, step0=True)
    assert np.array_equal(sa, sb)
    assert {k: b[k] for k in a} == a  # every A9.4 field, exactly
    c, _ = s0.step0_stats(W, TH)
    assert (b["a93_ks"], b["a93_n_above_tw99"], b["a93_ks_over_a"], b["a93_ks_pass"]) == \
        (c["ks"], c["n_above_tw99"], c["ks_over_a"], c["ks_pass"])


def test_step0_fields_only_at_step0():
    b, _ = es.matrix_record(np.random.default_rng(0).standard_normal((32, 64)), TH)
    assert not any(k.startswith("a93_") for k in b)

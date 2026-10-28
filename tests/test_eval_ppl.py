"""Evaluator on Pythia-70M (step143000 from the local cache), with random tokens except in test_eval_tokens."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rmt.intervene import draw  # noqa: E402
from rmt.surgery import get_matrix, modified  # noqa: E402

TOL = 1e-5
LAYER = 3


@pytest.fixture(scope="module")
def ev():
    from eval_ppl import Evaluator, load_model
    try:
        model = load_model("70m", "step143000")
    except OSError:
        pytest.skip("pythia-70m@step143000 not in the local cache")
    tokens = torch.randint(0, 50000, (4, 512), generator=torch.Generator().manual_seed(0))
    return Evaluator(model, tokens)


def unit_draw(ev, t):
    from stage1_gate_and_regime import spectrum
    W = get_matrix(ev.model, LAYER, t)
    return draw(W, spectrum(W)[2], 1.0, seed=0).bulk


def test_cached_from_layer_0_matches_full_forward(ev):
    ev.stream(0)
    assert np.abs(ev.nll_from(0) - ev.nll()).max() <= TOL


@pytest.mark.parametrize("t", ["Q", "mlp.dense_h_to_4h"])
def test_cached_matches_uncached_on_one_unit(ev, t):
    ev.stream(LAYER)  # on the unmodified model
    Y = unit_draw(ev, t)
    with modified(ev.model, [(LAYER, t, Y)]):
        cached, uncached = ev.nll_from(LAYER), ev.nll()
    print(f"{t}: max |cached - uncached| = {np.abs(cached - uncached).max():.2e}")
    assert np.abs(cached - uncached).max() <= TOL
    assert np.abs(cached - ev.nll()).max() > 1e-3  # the intervention did change the NLL


def test_no_op_unit_gives_identical_nll(ev):
    ev.stream(LAYER)
    before = ev.nll_from(LAYER)
    with modified(ev.model, [(LAYER, "V", get_matrix(ev.model, LAYER, "V"))]):
        assert np.array_equal(ev.nll_from(LAYER), before)


def test_stream_advances_and_rewinds(ev):
    ev.stream(LAYER)
    a = ev.nll_from(LAYER)
    ev.stream(LAYER + 1)
    ev.stream(LAYER)  # rewinds: recomputed from the embeddings
    assert np.array_equal(ev.nll_from(LAYER), a)


def test_nll_from_refuses_wrong_layer(ev):
    ev.stream(1)
    with pytest.raises(RuntimeError):
        ev.nll_from(2)


def test_eval_tokens():
    from eval_ppl import eval_tokens
    try:
        tokens = eval_tokens()
    except OSError as e:
        pytest.skip(f"eval set not available: {e}")
    assert tokens.shape == (200, 512) and tokens.dtype == torch.long
    assert torch.equal(tokens, eval_tokens())


def test_batch_2_matches_batch_1_on_one_unit(ev):
    from eval_ppl import Evaluator
    ev2 = Evaluator(ev.model, ev.tokens, batch_size=2)
    ev.stream(LAYER)
    ev2.stream(LAYER)
    with modified(ev.model, [(LAYER, "Q", unit_draw(ev, "Q"))]):
        one, two = ev.nll_from(LAYER), ev2.nll_from(LAYER)
        assert np.abs(ev2.nll() - one).max() <= TOL
    print(f"max |batch 2 - batch 1| = {np.abs(two - one).max():.2e}")
    assert two.shape == one.shape and np.abs(two - one).max() <= TOL

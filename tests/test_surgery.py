"""Model surgery on Pythia-70M (step143000 from the local cache) with random tokens; no eval data."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rmt.surgery import get_matrix, modified, set_matrix  # noqa: E402

TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
MODEL, REV = "70m", "step143000"


@pytest.fixture(scope="module")
def model():
    from transformers import GPTNeoXForCausalLM
    try:
        m = GPTNeoXForCausalLM.from_pretrained(f"EleutherAI/pythia-{MODEL}", revision=REV,
                                               local_files_only=True, dtype=torch.float32)
    except OSError:
        pytest.skip(f"pythia-{MODEL}@{REV} not in the local cache")
    return m.eval()


@pytest.fixture(scope="module")
def tokens():
    return torch.randint(0, 50000, (2, 128), generator=torch.Generator().manual_seed(0))


def nll(model, x):
    with torch.inference_mode():
        logits = model(x).logits[:, :-1]
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1),
                                                 reduction="none")


def state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_get_matrix_matches_gate_loader(model):
    """Same oriented matrices as scripts/pythia.py, which the regime gate and r use."""
    from pythia import load_layer, open_rev
    with open_rev(MODEL, REV) as f:
        ref = load_layer(f, 2, model.config.num_attention_heads)
    for t in TYPES:
        assert np.array_equal(get_matrix(model, 2, t), ref[t]), t


@pytest.mark.parametrize("t", TYPES)
def test_no_op_gives_identical_nll(model, tokens, t):
    before, s0 = nll(model, tokens), state(model)
    set_matrix(model, 3, t, get_matrix(model, 3, t))
    s1 = state(model)
    assert all(torch.equal(s0[k], s1[k]) for k in s0)
    assert torch.equal(nll(model, tokens), before)


@pytest.mark.parametrize("j,t", list(enumerate("QKV")))
def test_qkv_write_touches_only_its_rows(model, j, t):
    w = model.gpt_neox.layers[1].attention.query_key_value.weight
    heads, hidden = model.config.num_attention_heads, w.shape[1]
    s0 = state(model)
    Y = get_matrix(model, 1, t)
    with modified(model, [(1, t, Y + 1.0)]):
        diff = (w.detach() != s0["gpt_neox.layers.1.attention.query_key_value.weight"])
        per_head = diff.view(heads, 3, hidden // heads, hidden)
        assert per_head[:, j].all()  # every entry of this block changed
        assert not per_head[:, [i for i in range(3) if i != j]].any()  # the other two blocks did not
        s1 = state(model)
        changed = [k for k in s0 if not torch.equal(s0[k], s1[k])]
        assert changed == ["gpt_neox.layers.1.attention.query_key_value.weight"]
        assert np.array_equal(get_matrix(model, 1, t), (Y + 1.0).astype(np.float32).astype(np.float64))
    s2 = state(model)
    assert all(torch.equal(s0[k], s2[k]) for k in s0)


@pytest.mark.parametrize("t", TYPES[3:])
def test_other_types_write_back_in_orientation(model, t):
    Y = get_matrix(model, 0, t)
    Z = np.random.default_rng(0).standard_normal(Y.shape)
    s0 = state(model)
    with modified(model, [(0, t, Z)]):
        assert np.array_equal(get_matrix(model, 0, t), Z.astype(np.float32).astype(np.float64))
        s1 = state(model)
        assert [k for k in s0 if not torch.equal(s0[k], s1[k])] == [f"gpt_neox.layers.0.{t}.weight"]
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in s0.items())


def test_modified_restores_after_error(model, tokens):
    before = nll(model, tokens)
    with pytest.raises(RuntimeError):
        with modified(model, [(4, "Q", np.zeros((512, 512))), (4, "K", np.zeros((512, 512)))]):
            raise RuntimeError
    assert torch.equal(nll(model, tokens), before)


def test_rejects_wrong_shape(model):
    with pytest.raises(ValueError):
        set_matrix(model, 0, "Q", np.zeros((512, 511)))

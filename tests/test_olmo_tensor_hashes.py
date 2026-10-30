"""scripts/olmo_tensor_hashes.py helpers on small arrays; no download."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import olmo_tensor_hashes as H  # noqa: E402


def rec(W):
    return dict(raw=H.sha(W), neg=H.sha(-W), T=H.sha(W.T), negT=H.sha(-W.T))


def test_groups_and_related_pairs():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((4, 4)).astype(np.float32), rng.standard_normal((4, 4)).astype(np.float32)
    n = lambda i, p: f"model.layers.{i}.self_attn.{p}_proj.weight"
    hashes = {n(0, "q"): rec(A), n(14, "q"): rec(A.copy()), n(4, "q"): rec(B), n(7, "o"): rec(-B.T),
              n(1, "k"): rec(rng.standard_normal((4, 4)).astype(np.float32))}
    assert H.groups({k: v["raw"] for k, v in hashes.items()}) == [sorted([n(0, "q"), n(14, "q")])]
    rel = {(p["a"], p["b"]): p["relation"] for p in H.related_pairs(hashes)}
    assert rel == {(n(0, "q"), n(14, "q")): "a == b", (n(4, "q"), n(7, "o")): "a == -b^T"}


def test_raw_groups_as_loader_keys():
    g = [["model.layers.0.self_attn.q_proj.weight", "model.layers.14.self_attn.q_proj.weight"],
         ["model.norm.weight", "model.layers.0.post_attention_layernorm.weight"]]
    assert H.raw_groups_as_loader_keys(g) == [["q/0", "q/14"]]

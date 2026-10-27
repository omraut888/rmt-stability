"""Read and write one weight matrix of a GPT-NeoX model in place (H5, Amendment 4).

Matrices are named and oriented as in scripts/pythia.py: Q, K and V are split
per head from the fused query_key_value weight, whose output rows are laid out
heads x (q, k, v) x head_size (transformers' GPTNeoXAttention views the fused
output as (..., heads, 3 * head_size) and chunks it in three). Each matrix is
oriented m <= n (rmt.mp.orient). Only weights are touched, never biases.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from rmt.mp import orient

QKV = "QKV"


def _weight(model, layer: int, t: str) -> torch.Tensor:
    block = model.gpt_neox.layers[layer]
    if t in QKV:
        return block.attention.query_key_value.weight
    if t == "attention.dense":
        return block.attention.dense.weight
    if t in ("mlp.dense_h_to_4h", "mlp.dense_4h_to_h"):
        return getattr(block.mlp, t.split(".")[1]).weight
    raise ValueError(f"unknown matrix type {t!r}")


def _block(model, layer: int, t: str) -> torch.Tensor:
    """View of the (out x in) matrix of type t inside its weight; writes go through."""
    w = _weight(model, layer, t).data
    if t not in QKV:
        return w
    heads = model.config.num_attention_heads
    hidden = w.shape[1]
    return w.view(heads, 3, hidden // heads, hidden)[:, QKV.index(t)]  # heads x head_size x in


def get_matrix(model, layer: int, t: str) -> np.ndarray:
    """Oriented float64 copy of matrix t in layer `layer`."""
    b = _block(model, layer, t)
    W = b.reshape(-1, b.shape[-1]).detach().cpu().to(torch.float64).numpy()  # MPS has no float64
    return orient(W)[0].copy()


def set_matrix(model, layer: int, t: str, Y: np.ndarray) -> None:
    """Write the oriented matrix Y into matrix t of layer `layer`, in the weight's dtype."""
    b = _block(model, layer, t)
    out_in = (int(np.prod(b.shape[:-1])), b.shape[-1])
    W = Y.T if Y.shape != out_in else Y
    if W.shape != out_in:
        raise ValueError(f"{t} layer {layer}: shape {Y.shape} does not fit {out_in}")
    with torch.no_grad():
        b.copy_(torch.from_numpy(np.ascontiguousarray(W)).to(b.dtype).reshape(b.shape))


@contextmanager
def modified(model, changes):
    """Apply [(layer, type, oriented matrix), ...] for the duration of the block, then restore.

    The touched weights are saved first and copied back bit for bit on exit.
    """
    saved = {}
    for layer, t, _ in changes:
        w = _weight(model, layer, t)
        saved.setdefault(id(w), (w, w.detach().clone()))
    try:
        for layer, t, Y in changes:
            set_matrix(model, layer, t, Y)
        yield model
    finally:
        with torch.no_grad():
            for w, orig in saved.values():
                w.copy_(orig)

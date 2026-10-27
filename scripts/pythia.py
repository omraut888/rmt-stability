"""Pythia checkpoints from the local Hugging Face cache: config, matrix shapes, layer loading.

Nothing is downloaded (scripts/download_checkpoints.py does that). Models are
named by size ("70m", "160m", "410m"); the repo is EleutherAI/pythia-<size>.

Matrices per layer, oriented m <= n: Q, K, V split per head from
query_key_value as in transformers' GPTNeoXAttention (heads x 3 * head_size,
then thirds), attention.dense, mlp.dense_h_to_4h, mlp.dense_4h_to_h.
"""
import json

import numpy as np
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open

from rmt.mp import orient

TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
REVISIONS = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]


def repo(model):
    return f"EleutherAI/pythia-{model}"


def cached(model, filename, rev):
    path = try_to_load_from_cache(repo(model), filename, revision=rev)
    if not isinstance(path, str):
        raise FileNotFoundError(f"{repo(model)}@{rev}/{filename} not in the local cache;"
                                f" run scripts/download_checkpoints.py --model {model}")
    return path


def config(model, rev="step143000"):
    with open(cached(model, "config.json", rev)) as f:
        return json.load(f)


def shapes(cfg):
    """{shape name: (m, n)} of the oriented matrices, from config.json alone."""
    h, f = cfg["hidden_size"], cfg["intermediate_size"]
    return {f"{h}x{h}": (h, h), f"{h}x{f}": (h, f)}


def open_rev(model, rev):
    return safe_open(cached(model, "model.safetensors", rev), "np")


def load_layer(f, i, n_heads):
    """{type: oriented float64 matrix} for layer i of an open safetensors file."""
    pre = f"gpt_neox.layers.{i}."
    qkv = f.get_tensor(pre + "attention.query_key_value.weight").astype(np.float64)
    hidden = qkv.shape[1]
    per_head = qkv.reshape(n_heads, 3, hidden // n_heads, hidden)  # heads x (q, k, v) x head_size x in
    mats = {t: per_head[:, j].reshape(hidden, hidden) for j, t in enumerate("QKV")}
    for t in TYPES[3:]:
        mats[t] = f.get_tensor(pre + t + ".weight").astype(np.float64)
    return {t: orient(W)[0] for t, W in mats.items()}

"""Pythia checkpoints from the local Hugging Face cache: config, matrix shapes, layer loading.

Nothing is downloaded (scripts/download_checkpoints.py does that). Models are
named by size ("70m", "160m", "410m"); the repo is EleutherAI/pythia-<size>.

BinCheckpoint reads a streamed folder of fp16 pytorch_model*.bin files instead
(Pythia-1B to 12B, A9.1): one file, or shards listed in pytorch_model.bin.index.json,
with only one shard loaded (memory-mapped) at a time.

Matrices per layer, oriented m <= n: Q, K, V split per head from
query_key_value as in transformers' GPTNeoXAttention (heads x 3 * head_size,
then thirds), attention.dense, mlp.dense_h_to_4h, mlp.dense_4h_to_h.
"""
import json
import re
from pathlib import Path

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


BIN_INDEX = "pytorch_model.bin.index.json"
BIN_SINGLE = "pytorch_model.bin"
_BIN_SHARD = re.compile(r"pytorch_model(-\d{5}-of-\d{5})?\.bin")


def bin_files(name):
    """Streaming predicate: config.json, the .bin index and every pytorch_model*.bin shard."""
    return name in ("config.json", BIN_INDEX) or bool(_BIN_SHARD.fullmatch(name))


class BinCheckpoint:
    """get_tensor over a folder of pytorch_model*.bin files, one shard in memory at a time.

    With pytorch_model.bin.index.json the tensor's shard comes from its weight_map;
    without it the folder must hold a single pytorch_model.bin. Shards are loaded
    memory-mapped with weights_only=True, and the previous shard is dropped when the
    next one is needed, so peak memory is one shard. Tensors come back as float32
    numpy arrays (fp16 converts exactly), as polypythia_regime.TorchState returns them;
    load_layer converts to float64.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        index = self.folder / BIN_INDEX
        if index.exists():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        elif (self.folder / BIN_SINGLE).exists():
            self.weight_map = None
        else:
            raise FileNotFoundError(f"{self.folder}: neither {BIN_INDEX} nor {BIN_SINGLE}")
        self._shard, self._sd = None, None
        self.loads = []  # shard file names in the order they were loaded

    def shard_of(self, name):
        if self.weight_map is None:
            return BIN_SINGLE
        if name not in self.weight_map:
            raise KeyError(f"{name} is not in {self.folder / BIN_INDEX}")
        return self.weight_map[name]

    def get_tensor(self, name):
        import torch
        shard = self.shard_of(name)
        if shard != self._shard:
            self._sd = None  # drop the previous shard before mapping the next
            self._sd = torch.load(self.folder / shard, map_location="cpu", weights_only=True, mmap=True)
            self._shard = shard
            self.loads.append(shard)
        return self._sd[name].float().numpy()

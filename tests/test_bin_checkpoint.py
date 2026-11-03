"""BinCheckpoint: fp16 pytorch_model*.bin, single or sharded, gives the same matrices as the other loaders."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pythia import TYPES, BinCheckpoint, bin_files, load_layer  # noqa: E402
from polypythia_regime import TorchState  # noqa: E402

HIDDEN, HEADS, LAYERS = 8, 2, 3


def state_dict(seed=0):
    g = torch.Generator().manual_seed(seed)
    sd = {"gpt_neox.embed_in.weight": torch.randn(10, HIDDEN, generator=g)}
    for i in range(LAYERS):
        pre = f"gpt_neox.layers.{i}."
        sd[pre + "attention.query_key_value.weight"] = torch.randn(3 * HIDDEN, HIDDEN, generator=g)
        sd[pre + "attention.dense.weight"] = torch.randn(HIDDEN, HIDDEN, generator=g)
        sd[pre + "mlp.dense_h_to_4h.weight"] = torch.randn(4 * HIDDEN, HIDDEN, generator=g)
        sd[pre + "mlp.dense_4h_to_h.weight"] = torch.randn(HIDDEN, 4 * HIDDEN, generator=g)
    return {k: v.half() for k, v in sd.items()}


def write_sharded(folder, sd, n_shards):
    """Split by layer as transformers does, with one layer straddling two shards."""
    folder.mkdir(parents=True)
    names = list(sd)
    cuts = np.array_split(np.arange(len(names)), n_shards)
    weight_map = {}
    for j, idx in enumerate(cuts, 1):
        shard = f"pytorch_model-{j:05d}-of-{n_shards:05d}.bin"
        torch.save({names[i]: sd[names[i]] for i in idx}, folder / shard)
        weight_map.update({names[i]: shard for i in idx})
    (folder / "pytorch_model.bin.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def layers(f):
    return [load_layer(f, i, HEADS) for i in range(LAYERS)]


def test_sharded_single_and_torchstate_agree(tmp_path):
    sd = state_dict()
    single = tmp_path / "single"
    single.mkdir()
    torch.save(sd, single / "pytorch_model.bin")
    write_sharded(tmp_path / "sharded", sd, 3)
    ref = layers(TorchState(single / "pytorch_model.bin"))
    for f in (BinCheckpoint(single), BinCheckpoint(tmp_path / "sharded")):
        got = layers(f)
        for a, b in zip(got, ref):
            assert set(a) == set(TYPES)
            assert all(a[t].dtype == np.float64 and np.array_equal(a[t], b[t]) for t in TYPES)


def test_matches_safetensors_loader(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file
    sd = state_dict(1)
    save_file(sd, str(tmp_path / "model.safetensors"))
    write_sharded(tmp_path / "sharded", sd, 2)
    ref = layers(safe_open(str(tmp_path / "model.safetensors"), "np"))
    got = layers(BinCheckpoint(tmp_path / "sharded"))
    assert all(np.array_equal(a[t], b[t]) for a, b in zip(got, ref) for t in TYPES)


def test_loads_each_shard_once_in_layer_order(tmp_path):
    write_sharded(tmp_path / "sharded", state_dict(), 3)
    f = BinCheckpoint(tmp_path / "sharded")
    layers(f)
    assert len(f.loads) == len(set(f.loads)) and f.loads == sorted(f.loads)


def test_missing_tensor_and_missing_files(tmp_path):
    write_sharded(tmp_path / "sharded", state_dict(), 2)
    with pytest.raises(KeyError):
        BinCheckpoint(tmp_path / "sharded").get_tensor("nope")
    with pytest.raises(FileNotFoundError):
        BinCheckpoint(tmp_path)


def test_bin_files_predicate():
    keep = ["config.json", "pytorch_model.bin", "pytorch_model.bin.index.json", "pytorch_model-00002-of-00003.bin"]
    drop = ["model.safetensors", "model-00001-of-00002.safetensors", "tokenizer.json", "pytorch_model.bin.bak"]
    assert all(bin_files(n) for n in keep) and not any(bin_files(n) for n in drop)

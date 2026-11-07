"""step0_extension (A9.3 step-0 check, A9.7 (v) integrity) on a synthetic fp16 checkpoint with planted copies."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import outputs  # noqa: E402
import step0_extension as s0  # noqa: E402
from pythia import TYPES  # noqa: E402
from stage1_gate_and_regime import spectrum  # noqa: E402
from rmt.mp import ks_vs_mp  # noqa: E402

HIDDEN, HEADS, LAYERS, FF = 64, 4, 3, 256
CFG = dict(num_hidden_layers=LAYERS, num_attention_heads=HEADS, hidden_size=HIDDEN, intermediate_size=FF)
TH = {f"{HIDDEN}x{HIDDEN}": dict(ks_q99=0.05, ipr_q99=4.0), f"{HIDDEN}x{FF}": dict(ks_q99=0.05, ipr_q99=4.0)}


def state_dict():
    g = torch.Generator().manual_seed(0)
    sd = {s0.EMBED: torch.randn(10, HIDDEN, generator=g)}
    for i in range(LAYERS):
        pre = f"gpt_neox.layers.{i}."
        sd[pre + "attention.query_key_value.weight"] = torch.randn(3 * HIDDEN, HIDDEN, generator=g)
        sd[pre + "attention.query_key_value.bias"] = torch.zeros(3 * HIDDEN)
        sd[pre + "attention.dense.weight"] = torch.randn(HIDDEN, HIDDEN, generator=g)
        sd[pre + "mlp.dense_h_to_4h.weight"] = torch.randn(FF, HIDDEN, generator=g)
        sd[pre + "mlp.dense_4h_to_h.weight"] = torch.randn(HIDDEN, FF, generator=g)
    L = "gpt_neox.layers.{}."
    sd[L.format(2) + "attention.query_key_value.weight"] = sd[L.format(0) + "attention.query_key_value.weight"].clone()
    sd[L.format(1) + "attention.dense.weight"] = 0.5 * sd[L.format(0) + "attention.dense.weight"]  # exact in fp16
    sd[L.format(2) + "attention.dense.weight"] = sd[L.format(0) + "attention.dense.weight"].T.clone()
    return {k: v.half() for k, v in sd.items()}


def write(folder, sd, shards=1):
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(CFG))
    if shards == 1:
        torch.save(sd, folder / "pytorch_model.bin")
        return folder
    names = list(sd)
    wm = {}
    for j, idx in enumerate(np.array_split(np.arange(len(names)), shards), 1):
        f = f"pytorch_model-{j:05d}-of-{shards:05d}.bin"
        torch.save({names[i]: sd[names[i]] for i in idx}, folder / f)
        wm.update({names[i]: f for i in idx})
    (folder / "pytorch_model.bin.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    return folder


def test_step0_stats_match_the_stage1_step0_gate():
    Y = np.random.default_rng(1).standard_normal((HIDDEN, FF))
    c, s = s0.step0_stats(Y, TH[f"{HIDDEN}x{FF}"])
    lam, _, r = spectrum(Y)
    assert c["ks"] == ks_vs_mp(lam, HIDDEN / FF) and c["n_above_tw99"] == r
    assert c["ks_over_a"] == c["ks"] / 0.05 and c["ks_pass"] == (c["ks"] < 0.02)
    assert np.allclose(s, np.linalg.svd(Y, compute_uv=False))


@pytest.mark.parametrize("shards", [1, 2])
def test_hashes_and_planted_copies(tmp_path, shards):
    folder = write(tmp_path / "ck", state_dict(), shards)
    tensors, embed = s0.tensor_records(folder)
    assert embed.shape == (10, HIDDEN) and {v["dtype"] for v in tensors.values()} == {"float16"}
    two_d = {n: v["sha256"] for n, v in tensors.items() if len(v["shape"]) == 2}
    other = {n: v["sha256"] for n, v in tensors.items() if len(v["shape"]) != 2}
    qkv = "gpt_neox.layers.{}.attention.query_key_value.weight"
    assert s0.groups(two_d) == [[qkv.format(0), qkv.format(2)]]
    assert len(s0.groups(other)) == 1  # the zero biases

    cells, svs, mhash, sketches, keep, pos, loads = s0.analyse(folder, CFG, TH, log=lambda s: None)
    assert set(cells) == {f"{t}/{i}" for t in TYPES for i in range(LAYERS)} and set(keep) == set(cells)
    assert s0.groups(mhash) == [["K/0", "K/2"], ["Q/0", "Q/2"], ["V/0", "V/2"]]
    copies = s0.scaled_copies(sketches)
    found = {(c["a"], c["b"]): c for c in copies["scaled_copies"]}
    assert found[("Q/0", "Q/2")]["scale"] == pytest.approx(1.0)
    assert found[("attention.dense/0", "attention.dense/1")]["scale"] == pytest.approx(2.0)
    assert ("attention.dense/0", "attention.dense/2^T") in found or ("attention.dense/0^T", "attention.dense/2") in found
    assert all(c["max_rel_residual"] < 1e-12 for c in found.values())
    assert copies["max_abs_corr_other_pairs"] < 0.15  # 64 x 64: the sketch resamples 4096 entries and copies["constant_sketches"] == []
    if shards == 2:
        assert loads == sorted(set(loads), key=loads.index)  # each shard loaded once


def test_a93_rule_limits():
    def cells(n_out, ks_bad=0):
        return {f"Q/{i}": dict(type="Q", ks=0.03 if i < ks_bad else 0.001, ks_over_a=1.0,
                               ks_pass=not i < ks_bad, n_above_tw99=1 if i < n_out else 0) for i in range(96)}
    assert s0.a93_verdict(cells(4), "1b")["verdict"] == "PASS"
    assert s0.a93_verdict(cells(5), "1b")["verdict"] == "FAIL"
    assert s0.a93_verdict(cells(0, ks_bad=1), "1b")["verdict"] == "FAIL"
    assert s0.OUTLIER_LIMIT == {"1b": 4, "1.4b": 5, "2.8b": 6, "6.9b": 6, "12b": 6}


def fake_main(monkeypatch, tmp_path, verdict="PASS"):
    folder = write(tmp_path / "ck", state_dict(), 2)
    files = sorted(p.name for p in folder.iterdir())
    sizes = {f: (folder / f).stat().st_size for f in files}
    committed = tmp_path / "committed"
    committed.mkdir(exist_ok=True)
    if verdict:
        (committed / "format_check.json").write_text(json.dumps(dict(verdict=verdict)))

    @contextmanager
    def streamed(repo, rev, wanted):
        assert (repo, rev) == ("EleutherAI/pythia-1b", "abc") and all(wanted(f) for f in files)
        yield folder, dict(sha="abc", files=files, bytes=sum(sizes.values()), download_s=0.0)

    import streaming
    monkeypatch.setattr(streaming, "streamed", streamed)
    monkeypatch.setattr(outputs, "COMMITTED_DIR", committed)
    monkeypatch.setattr(s0, "pinned", lambda m: ("EleutherAI/pythia-1b", "abc", sizes))
    monkeypatch.setattr(s0, "lfs_sha256", lambda r, c, f: {n: s0.file_sha256(folder / n) for n in f if n != "config.json"})
    monkeypatch.setattr(s0, "load_thresholds", lambda needed=None: TH)
    monkeypatch.setattr(s0, "N_MATRICES", {"1b": 6 * LAYERS})
    monkeypatch.setattr(sys, "argv", ["step0_extension.py", "--model", "1b", "--out-dir", str(tmp_path / "out")])
    s0.main()
    return tmp_path / "out"


def test_main_writes_all_outputs_and_refuses_to_overwrite(monkeypatch, tmp_path):
    out = fake_main(monkeypatch, tmp_path)
    check = json.loads((out / "step0_check_1b.json").read_text())
    integ = json.loads((out / "integrity_step0_1b.json").read_text())
    assert check["commit"] == "abc" and len(check["matrices"]) == 6 * LAYERS and check["verdict"] in ("PASS", "FAIL")
    assert all(v["matches_lfs"] for f, v in check["files"].items() if f != "config.json")
    assert integ["identical_matrices"] == [["K/0", "K/2"], ["Q/0", "Q/2"], ["V/0", "V/2"]]
    full = json.loads((out / "step0_check_1b_full.json").read_text())
    assert set(full["singular_values"]) == set(check["matrices"])
    z = np.load(out / "step0_sketch_1b.npz")
    labels = list(z["labels"])
    assert labels[-1] == s0.EMBED and len(labels) == 6 * LAYERS + 1
    j = labels.index("Q/1")
    assert z[f"m{j}"].shape == (s0.SKETCH,) and z[f"m{j}"].dtype == np.float32
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        s0.main()


@pytest.mark.parametrize("verdict, msg", [(None, "format check comes first"), ("STOP", "extension stops")])
def test_refuses_without_a_passing_format_check(monkeypatch, tmp_path, verdict, msg):
    with pytest.raises(SystemExit, match=msg):
        fake_main(monkeypatch, tmp_path, verdict)

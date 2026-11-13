"""extension_run: A9.10.2 file selection on the real audit and on edge cases, and a synthetic end-to-end run."""
import copy
import hashlib
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import extension_run as er  # noqa: E402
import outputs  # noqa: E402
import step0_extension as s0  # noqa: E402
import streaming  # noqa: E402

AUDIT = json.loads(er.AUDIT.read_text())
HIDDEN, HEADS, LAYERS, FF = 32, 4, 2, 128
CFG = dict(num_hidden_layers=LAYERS, num_attention_heads=HEADS, hidden_size=HIDDEN, intermediate_size=FF)


@pytest.mark.parametrize("model, rev, fmt, how", [
    ("1b", "step0", "bin", "accepted as step0's"),
    ("1b", "step72000", "bin", "unique"),
    ("1.4b", "step1000", "bin", "unique"),
    ("6.9b", "step143000", "bin", "unique"),
    ("12b", "step72000", "bin", "unique"),
    ("12b", "step143000", "bin", "provenance test VALID"),
    ("2.8b", "step36000", "bin", "unique"),
    ("2.8b", "step72000", "bin", "unique"),
])
def test_selection_on_the_real_audit(model, rev, fmt, how):
    s = er.choose_files(model, rev, AUDIT)
    assert s["format"] == fmt and how in s["how"]
    assert set(s["sha256"]) == set(s["files"])
    assert ("pytorch_model.bin.index.json" in s["extra"]) == (len(s["files"]) > 1)


def test_2_8b_shards_need_their_format_check(tmp_path):
    with pytest.raises(SystemExit, match="format_check_2.8b.json"):
        er.choose_files("2.8b", "step1000", AUDIT, tmp_path)
    (tmp_path / "format_check_2.8b.json").write_text(json.dumps(dict(verdict="PASS")))
    s = er.choose_files("2.8b", "step1000", AUDIT, tmp_path)
    assert s["format"] == "safetensors" and s["files"] == ["model-00001-of-00002.safetensors",
                                                           "model-00002-of-00002.safetensors"]
    assert s["extra"] == ["config.json", "model.safetensors.index.json"]  # the single file is stale, not used
    (tmp_path / "format_check_2.8b.json").write_text(json.dumps(dict(verdict="STOP")))
    with pytest.raises(SystemExit, match="verdict PASS"):
        er.choose_files("2.8b", "step1000", AUDIT, tmp_path)


def test_2_8b_step143000_is_invalid():
    with pytest.raises(er.InvalidCheckpoint, match="invalid"):
        er.choose_files("2.8b", "step143000", AUDIT)


def test_12b_step143000_needs_a_valid_provenance_test(tmp_path):
    with pytest.raises(er.InvalidCheckpoint):
        er.choose_files("12b", "step143000", AUDIT, tmp_path)  # no provenance record here
    prov = json.loads((outputs.COMMITTED_DIR / "provenance_12b_step143000.json").read_text())
    bad = copy.deepcopy(prov)
    bad["files"]["pytorch_model-00003-of-00003.bin"]["assigned_to_target"] = False
    bad["verdict"] = "INVALID"
    (tmp_path / "provenance_12b_step143000.json").write_text(json.dumps(bad))
    with pytest.raises(er.InvalidCheckpoint):
        er.choose_files("12b", "step143000", AUDIT, tmp_path)


def test_1b_step0_acceptance_is_narrow():
    a = copy.deepcopy(AUDIT)
    b = a["branches"]["EleutherAI/pythia-1b"]
    b["step2"]["files"]["pytorch_model.bin"] = dict(b["step0"]["files"]["pytorch_model.bin"])  # now shared more widely
    with pytest.raises(er.InvalidCheckpoint):
        er.choose_files("1b", "step0", a)


# ---- synthetic end-to-end ----

def trajectory():
    g = torch.Generator().manual_seed(0)
    sd = {er.EMBED: torch.randn(10, HIDDEN, generator=g)}
    for i in range(LAYERS):
        pre = f"gpt_neox.layers.{i}."
        sd[pre + "attention.query_key_value.weight"] = torch.randn(3 * HIDDEN, HIDDEN, generator=g)
        sd[pre + "attention.dense.weight"] = torch.randn(HIDDEN, HIDDEN, generator=g)
        sd[pre + "mlp.dense_h_to_4h.weight"] = torch.randn(FF, HIDDEN, generator=g)
        sd[pre + "mlp.dense_4h_to_h.weight"] = torch.randn(HIDDEN, FF, generator=g)
    later = {k: v + 0.05 * torch.randn(*v.shape, generator=g) for k, v in sd.items()}
    mid = {k: (sd[k] + later[k]) / 2 for k in sd}
    return {"step0": {k: v.half() for k, v in sd.items()}, "step1000": {k: v.half() for k, v in later.items()},
            "step512": {k: v.half() for k, v in mid.items()},
            "step128": {k: (0.75 * sd[k] + 0.25 * later[k]).half() for k in sd}}  # distinct bytes (A9.10.2)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    traj = trajectory()
    hub = tmp_path / "hub"
    branches = {}
    for rev, sd in traj.items():
        d = hub / rev
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(CFG))
        torch.save(sd, d / "pytorch_model.bin")
        h = hashlib.sha256((d / "pytorch_model.bin").read_bytes()).hexdigest()
        branches[rev] = dict(commit=f"c-{rev}", files={"pytorch_model.bin": dict(size=1, sha256=h)})
    audit = {"branches": {"EleutherAI/pythia-1b": branches}}
    shp = {"32x32": dict(ks_q99=1.0, ipr_q99=100.0, ks_q99_ci95=[0.9, 1.1]),
           "32x128": dict(ks_q99=1.0, ipr_q99=100.0, ks_q99_ci95=[0.9, 1.1])}
    committed = tmp_path / "committed"
    committed.mkdir()
    (committed / "format_check.json").write_text(json.dumps(dict(verdict="PASS")))
    keys = [f"{t}/{i}" for t in er.TYPES for i in range(LAYERS)]
    (committed / "step0_check_1b.json").write_text(json.dumps(dict(verdict="PASS", matrices={k: dict(ks=0.0) for k in keys})))
    meta = {"pythia": {"EleutherAI/pythia-1b": dict(config=CFG, branches={r: dict(commit=f"c-{r}") for r in traj})}}
    (tmp_path / "hf_meta.json").write_text(json.dumps(meta))
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    monkeypatch.setattr(er, "HF_META", tmp_path / "hf_meta.json")
    monkeypatch.setattr(er, "AUDIT", tmp_path / "audit.json")
    monkeypatch.setattr(er, "load_thresholds", lambda needed=None: shp)
    monkeypatch.setattr(outputs, "COMMITTED_DIR", committed)
    monkeypatch.setattr(er, "N_MATRICES", {"1b": 6 * LAYERS})

    @contextmanager
    def streamed(repo, rev, wanted):
        rv = rev.removeprefix("c-")
        folder = tmp_path / "stream" / rv
        folder.mkdir(parents=True)
        for f in wanted:
            shutil.copyfile(hub / rv / f, folder / f)
        try:
            yield folder, dict(sha=rev, files=sorted(wanted), bytes=1, download_s=0.0)
        finally:
            shutil.rmtree(folder)
    monkeypatch.setattr(streaming, "streamed", streamed)
    return tmp_path, traj


def run(tmp_path, rev, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extension_run.py", "--model", "1b", "--revision", rev,
                                      "--out-dir", str(tmp_path / "out")])
    er.main()
    return json.loads((tmp_path / "out" / f"ext_1b_{rev}.json").read_text())


def test_step0_then_restart_cosines(fake, monkeypatch):
    tmp_path, traj = fake
    with pytest.raises(SystemExit, match="step-0 sketch"):  # the restart reference must exist first
        run(tmp_path, "step1000", monkeypatch)
    rec0 = run(tmp_path, "step0", monkeypatch)
    assert rec0["n_matrices"] == 12 and rec0["selection"].startswith("unique")
    assert "a93_rerun" in rec0 and "step0_cosine" not in rec0
    # use the run's own step0 sketches as the A9.3 reference, as step0_extension would have written them
    shutil.copyfile(tmp_path / "out" / "ext_sketch_1b_step0.npz", tmp_path / "out" / "step0_sketch_1b.npz")
    rec = run(tmp_path, "step1000", monkeypatch)
    r = rec["step0_cosine"]
    assert r["n"] == 4 * LAYERS and 0.99 < r["median"] < 1 and r["above_threshold"] is True  # tiny drift
    assert "restart" not in r and "restart" not in rec  # decided with the previous checkpoint (A9.11.2)
    assert 0.99 < r["embed_in_cosine"] < 1
    # an independent cosine for one matrix, on the A9.9 positions
    Y = torch.cat([traj["step0"]["gpt_neox.layers.1.mlp.dense_h_to_4h.weight"].float()]).numpy().astype(np.float64).T
    Z = traj["step1000"]["gpt_neox.layers.1.mlp.dense_h_to_4h.weight"].float().numpy().astype(np.float64).T
    rows, cols = s0.sketch_positions(*Y.shape)
    a, b = Y[rows, cols], Z[rows, cols]
    assert abs(r["cosines"]["mlp.dense_h_to_4h/1"] - a @ b / np.linalg.norm(a) / np.linalg.norm(b)) < 1e-12
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        run(tmp_path, "step1000", monkeypatch)


def test_resume_gives_the_same_record(fake, monkeypatch):
    tmp_path, _ = fake
    whole = run(tmp_path, "step0", monkeypatch)
    out = tmp_path / "out"
    sketch_whole = dict(np.load(out / "ext_sketch_1b_step0.npz"))
    for f in out.iterdir():
        f.unlink()
    real, calls = er.matrix_record, []

    def interrupted(Y, th, step0=False):
        calls.append(1)
        if len(calls) == 7:  # the first matrix of layer 1
            raise KeyboardInterrupt("node lost")
        return real(Y, th, step0)
    monkeypatch.setattr(er, "matrix_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, "step0", monkeypatch)
    assert json.loads((out / er.partial_name("1b", "step0")).read_text())["done"] == [0]
    monkeypatch.setattr(er, "matrix_record", real)
    resumed = run(tmp_path, "step0", monkeypatch)
    assert resumed["resumed"] is True and not (out / er.partial_name("1b", "step0")).exists()
    assert resumed["matrices"] == whole["matrices"] and resumed["pass_counts"] == whole["pass_counts"]
    sketch = dict(np.load(out / "ext_sketch_1b_step0.npz"))
    assert sketch.keys() == sketch_whole.keys() and all(np.array_equal(sketch[k], sketch_whole[k]) for k in sketch)


def test_refuses_without_committed_step0_check(fake, monkeypatch):
    tmp_path, _ = fake
    (outputs.COMMITTED_DIR / "step0_check_1b.json").unlink()
    with pytest.raises(SystemExit, match="step0_check_1b.json"):
        run(tmp_path, "step0", monkeypatch)


def test_step0_cosine_also_at_step512_not_at_step128(fake, monkeypatch):
    tmp_path, _ = fake
    run(tmp_path, "step0", monkeypatch)
    shutil.copyfile(tmp_path / "out" / "ext_sketch_1b_step0.npz", tmp_path / "out" / "step0_sketch_1b.npz")
    assert er.COSINE_REVS == ["step512", "step1000", "step36000", "step72000", "step143000"]
    r512 = run(tmp_path, "step512", monkeypatch)["step0_cosine"]
    r1000 = run(tmp_path, "step1000", monkeypatch)["step0_cosine"]
    assert r512["n"] == 4 * LAYERS and r512["median"] > r1000["median"]  # halfway: closer to step0
    assert "step0_cosine" not in run(tmp_path, "step128", monkeypatch)

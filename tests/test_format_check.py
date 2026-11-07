"""format_check (A9.4): both formats computed with the same code, differences and verdict reported."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.numpy import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import format_check as fc  # noqa: E402
from pythia import TYPES  # noqa: E402

HIDDEN, HEADS, LAYERS, FF = 64, 4, 2, 256  # at 32 x 32 the KS sup sits where fp16 rounding does not move it
CFG = dict(num_hidden_layers=LAYERS, num_attention_heads=HEADS, hidden_size=HIDDEN, intermediate_size=FF)
LOOSE = {f"{HIDDEN}x{HIDDEN}": dict(ks_q99=1.0, ipr_q99=100.0), f"{HIDDEN}x{FF}": dict(ks_q99=1.0, ipr_q99=100.0)}


def weights(seed=0):
    rng = np.random.default_rng(seed)
    w = {}
    for i in range(LAYERS):
        pre = f"gpt_neox.layers.{i}."
        w[pre + "attention.query_key_value.weight"] = rng.standard_normal((3 * HIDDEN, HIDDEN))
        w[pre + "attention.dense.weight"] = rng.standard_normal((HIDDEN, HIDDEN))
        w[pre + "mlp.dense_h_to_4h.weight"] = rng.standard_normal((FF, HIDDEN))
        w[pre + "mlp.dense_4h_to_h.weight"] = rng.standard_normal((HIDDEN, FF))
    return {k: (0.02 * v).astype(np.float32) for k, v in w.items()}


def checkpoint(folder, f32, fp16_exact):
    """model.safetensors (F32) and pytorch_model.bin (fp16) of the same weights.

    fp16_exact: the F32 file holds the fp16-rounded values, so both formats are equal."""
    folder.mkdir(parents=True, exist_ok=True)
    half = {k: torch.from_numpy(v).half() for k, v in f32.items()}
    sf = {k: h.float().numpy() for k, h in half.items()} if fp16_exact else f32
    save_file(sf, str(folder / "model.safetensors"))
    torch.save(half, folder / "pytorch_model.bin")
    (folder / "config.json").write_text(json.dumps(CFG))
    return folder


def run(folder, th):
    fmts = fc.open_formats(folder)
    cells, svs = fc.analyse(fmts, CFG, th, log=lambda s: None)
    return fmts, cells, svs


def test_equal_values_give_zero_differences_and_pass(tmp_path):
    fmts, cells, svs = run(checkpoint(tmp_path / "ck", weights(), fp16_exact=True), LOOSE)
    assert set(cells) == {f"{t}/{i}" for t in TYPES for i in range(LAYERS)}
    assert {f: sorted(set(r.dtypes.values())) for f, r in fmts.items()} == \
        {"safetensors": ["float32"], "bin": ["torch.float16"]}
    for k, c in cells.items():
        assert c["shape"] in LOOSE and len(svs[k]["bin"]) == HIDDEN
        for s in ("bulk_ks", "best_ks", "bulk_ipr", "r_tw99", "sigma_ratio"):
            assert c["safetensors"][s] == c["bin"][s], (k, s)
    rep = fc.compare(cells)
    assert rep["verdict"] == "PASS" and rep["n_matrices"] == 6 * LAYERS
    assert all(rep["largest_differences"][s]["max_abs"] == 0 for s in ("bulk_ks", "best_ks", "bulk_ipr", "r_tw99"))
    assert all(v == [] for v in rep["decisions_differing"].values())


def test_fp16_rounding_differences_are_reported(tmp_path):
    _, cells, _ = run(checkpoint(tmp_path / "ck", weights(), fp16_exact=False), LOOSE)
    rep = fc.compare(cells)
    d = rep["largest_differences"]
    assert 0 < d["bulk_ks"]["max_abs"] < 1e-2 and 0 < d["bulk_ipr"]["max_abs"]
    k = d["bulk_ks"]["at"]
    assert d["bulk_ks"]["max_abs"] == abs(cells[k]["safetensors"]["bulk_ks"] - cells[k]["bin"]["bulk_ks"])
    assert rep["verdict"] == "PASS"  # loose thresholds: every matrix passes in both formats


def test_a_threshold_between_the_two_values_stops(tmp_path):
    folder = checkpoint(tmp_path / "ck", weights(), fp16_exact=False)
    _, cells, _ = run(folder, LOOSE)
    k = max(cells, key=lambda k: abs(cells[k]["safetensors"]["bulk_ks"] - cells[k]["bin"]["bulk_ks"]))
    a, b = cells[k]["safetensors"]["bulk_ks"], cells[k]["bin"]["bulk_ks"]
    th = {s: dict(v) for s, v in LOOSE.items()}
    th[cells[k]["shape"]]["ks_q99"] = (a + b) / 2  # (a) passes in one format only
    _, cells2, _ = run(folder, th)
    rep = fc.compare(cells2)
    assert rep["verdict"] == "STOP"
    assert k in rep["decisions_differing"]["pass_a"]


def test_refuses_to_overwrite_and_reads_the_pinned_commit(tmp_path):
    (tmp_path / "format_check.json").write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "format_check.py"), "--out-dir", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "refusing to overwrite" in r.stderr
    sha, files, dtypes = fc.pinned_commit()
    assert sha == "f53e921d2afc99aed6c15e8b10b0699ac1d2811f"
    assert set(files) == set(fc.FILES) and dtypes == {"model.safetensors": {"F32": 196}}


def fake_main(monkeypatch, tmp_path, th):
    """main() on a local synthetic checkpoint: download, pinned commit and thresholds stubbed."""
    from contextlib import contextmanager
    import streaming
    folder = checkpoint(tmp_path / "ck", weights(), fp16_exact=False)
    sizes = {f: (folder / f).stat().st_size for f in fc.FILES}

    @contextmanager
    def streamed(repo, rev, wanted):
        assert (repo, rev, wanted) == (fc.REPO, "abc123", fc.FILES)
        yield folder, dict(sha="abc123", files=list(wanted), bytes=sum(sizes.values()), download_s=0.0)

    monkeypatch.setattr(streaming, "streamed", streamed)
    monkeypatch.setattr(fc, "pinned_commit", lambda: ("abc123", sizes, {}))
    monkeypatch.setattr(fc, "load_thresholds", lambda needed=None: th)
    monkeypatch.setattr(fc.outputs, "COMMITTED_DIR", tmp_path / "committed")
    monkeypatch.setattr(sys, "argv", ["format_check.py", "--out-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as e:
        fc.main()
    return e.value.code, json.loads((tmp_path / "out" / "format_check.json").read_text())


def test_main_writes_the_record_and_exits_0_on_pass(monkeypatch, tmp_path):
    code, rec = fake_main(monkeypatch, tmp_path, LOOSE)
    assert code == 0 and rec["verdict"] == "PASS" and rec["commit"] == "abc123"
    assert rec["stored_dtypes"] == {"safetensors": ["float32"], "bin": ["torch.float16"]}
    assert len(rec["matrices"]) == 6 * LAYERS and "singular_values" not in rec
    full = json.loads((tmp_path / "out" / "format_check_full.json").read_text())
    assert set(full["singular_values"]) == set(rec["matrices"])


def test_main_exits_2_on_a_differing_decision(monkeypatch, tmp_path):
    th = {s: dict(v) for s, v in LOOSE.items()}
    th[f"{HIDDEN}x{HIDDEN}"]["ipr_q99"] = 0.0  # (b) fails everywhere: same decision, still PASS
    code, rec = fake_main(monkeypatch, tmp_path / "a", th)
    assert code == 0 and rec["pass_counts"]["pass_b"] == {"safetensors": 2 * LAYERS, "bin": 2 * LAYERS}
    _, cells, _ = run(tmp_path / "a" / "ck", LOOSE)
    k = max(cells, key=lambda k: abs(cells[k]["safetensors"]["bulk_ipr"] - cells[k]["bin"]["bulk_ipr"]))
    th = {s: dict(v) for s, v in LOOSE.items()}
    th[cells[k]["shape"]]["ipr_q99"] = (cells[k]["safetensors"]["bulk_ipr"] + cells[k]["bin"]["bulk_ipr"]) / 2
    code, rec = fake_main(monkeypatch, tmp_path / "b", th)
    assert code == 2 and rec["verdict"] == "STOP" and rec["decisions_differing"]["pass_b"] == [k]

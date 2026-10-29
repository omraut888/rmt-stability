"""Streaming helpers for the A4.6 regime checks; no network (downloads are faked)."""
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import streaming  # noqa: E402

Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    monkeypatch.setattr(streaming, "STREAM_ROOT", tmp_path / "stream")
    monkeypatch.setattr(streaming, "plan", lambda repo, rev, wanted: ("abc123", [("w.bin", 2 * 10 ** 9)]))
    calls = []

    def download(repo, f, revision, local_dir):
        calls.append((repo, f, revision))
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / f).write_bytes(b"x")
    monkeypatch.setattr(streaming, "hf_hub_download", download)
    return calls


def test_disk_check_refuses_before_downloading(fake_hub, monkeypatch):
    monkeypatch.setattr(streaming.shutil, "disk_usage", lambda p: Usage(0, 0, 11 * 10 ** 9))  # 11 GB < 2 + 10
    with pytest.raises(streaming.DiskSpaceError):
        with streamed():
            pass
    assert fake_hub == []


def test_folder_is_deleted_after_use_and_after_an_error(fake_hub, monkeypatch):
    monkeypatch.setattr(streaming.shutil, "disk_usage", lambda p: Usage(0, 0, 50 * 10 ** 9))
    with streamed() as (folder, info):
        assert (folder / "w.bin").exists() and info["sha"] == "abc123"
    assert not folder.exists()
    with pytest.raises(ValueError):
        with streamed() as (folder, _):
            raise ValueError
    assert not folder.exists()
    assert all(rev == "abc123" for _, _, rev in fake_hub)  # pinned to the planned commit


def streamed():
    return streaming.streamed("org/repo", "step0", ["w.bin"])


def test_torch_state_reads_bin_like_safetensors(tmp_path):
    from polypythia_regime import TorchState
    w = torch.randn(4, 6, dtype=torch.float16)
    torch.save({"a.weight": w}, tmp_path / "pytorch_model.bin")
    got = TorchState(tmp_path / "pytorch_model.bin").get_tensor("a.weight")
    assert got.dtype == np.float32 and np.array_equal(got, w.float().numpy())


def test_olmo_refuses_without_its_thresholds(tmp_path, monkeypatch):
    import derive_regime_thresholds
    import olmo_regime
    monkeypatch.setattr(derive_regime_thresholds, "OUT_DIR", tmp_path)  # no regime_thresholds*.json
    monkeypatch.setattr(sys, "argv", ["olmo_regime.py", "--out-dir", str(tmp_path / "out")])
    monkeypatch.setattr(olmo_regime, "streamed", lambda *a: pytest.fail("downloaded before thresholds"))
    with pytest.raises(FileNotFoundError, match="2048x2048"):
        olmo_regime.main()

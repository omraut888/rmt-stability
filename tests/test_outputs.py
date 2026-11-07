"""outputs: extension results go outside the repo checkout and are never overwritten."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import outputs  # noqa: E402


def test_default_location(monkeypatch, tmp_path):
    monkeypatch.delenv("RMT_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("RMT_ROOT", raising=False)
    assert outputs.default_out_dir() == outputs.COMMITTED_DIR
    monkeypatch.setenv("RMT_ROOT", str(tmp_path))
    assert outputs.default_out_dir() == tmp_path / "outputs"
    monkeypatch.setenv("RMT_OUTPUT_DIR", str(tmp_path / "elsewhere"))
    assert outputs.default_out_dir() == tmp_path / "elsewhere"
    assert outputs.out_dir(None).is_dir() and outputs.out_dir(tmp_path / "flag") == tmp_path / "flag"


def test_refuses_existing_in_either_place(tmp_path):
    out, committed = tmp_path / "out", tmp_path / "committed"
    out.mkdir(), committed.mkdir()
    outputs.refuse_existing(out, ["a.json"], committed)
    (committed / "a.json").write_text("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        outputs.refuse_existing(out, ["a.json"], committed)
    (committed / "a.json").unlink()
    (out / "a.json").write_text("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        outputs.refuse_existing(out, ["a.json"], committed)

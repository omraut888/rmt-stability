"""record_stage1_hf_meta: reads refs and snapshot blobs from a Hugging Face cache layout."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import record_stage1_hf_meta as rec  # noqa: E402


def test_record_reads_refs_and_lfs_blob_hashes(tmp_path):
    repo = tmp_path / "models--EleutherAI--pythia-70m"
    sha = "a" * 64
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / sha).write_bytes(b"weights")
    (repo / "blobs" / "cfgblob").write_text("{}")
    (repo / "refs").mkdir()
    (repo / "refs" / "step0").write_text("c0ffee\n")
    snap = repo / "snapshots" / "c0ffee"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(repo / "blobs" / sha)
    (snap / "config.json").symlink_to(repo / "blobs" / "cfgblob")
    out = rec.record("70m", cache=tmp_path)["EleutherAI/pythia-70m"]
    assert out["step0"]["commit"] == "c0ffee"
    assert out["step0"]["files"]["model.safetensors"] == dict(blob=sha, size=7, sha256=sha)
    assert out["step0"]["files"]["config.json"]["sha256"] is None
    assert out["step1000"] is None  # a ref the cache does not hold is recorded as missing

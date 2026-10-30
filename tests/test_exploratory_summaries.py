"""Version-2 PolyPythia exclusion and OLMo file-identity helpers; no network."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo_checkpoint_hashes import same_files  # noqa: E402
from summary_polypythia_excl_restarts import EXCLUDED, exclude  # noqa: E402


def test_exclude_drops_exactly_the_restarted_checkpoints():
    full = {k: {} for k in EXCLUDED + ["410m/seed3/step72000", "410m/seed4/step72000", "70m/seed1/step143000"]}
    kept = exclude(full)
    assert sorted(kept) == ["410m/seed3/step72000", "410m/seed4/step72000", "70m/seed1/step143000"]


def test_exclude_refuses_when_an_excluded_checkpoint_is_missing():
    with pytest.raises(KeyError):
        exclude({EXCLUDED[0]: {}})


def test_same_files_uses_lfs_hash_then_blob_id():
    a = {"w.safetensors": dict(lfs_sha256="aa", blob_id=None), "config.json": dict(lfs_sha256=None, blob_id="c1"),
         "README.md": dict(lfs_sha256=None, blob_id="r")}
    b = {"w.safetensors": dict(lfs_sha256="bb", blob_id=None), "config.json": dict(lfs_sha256=None, blob_id="c1")}
    assert same_files(a, b) == {"config.json": True, "w.safetensors": False}

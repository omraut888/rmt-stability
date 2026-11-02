"""Version-2 PolyPythia exclusion and OLMo file-identity helpers; no network."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from olmo_checkpoint_hashes import same_files  # noqa: E402
from summary_polypythia_excl_restarts import EXCLUDED, exclude, gate_a_passes  # noqa: E402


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


def _cell(t, layer, ks, ipr, shape="8x8"):
    return dict(type=t, layer=layer, shape=shape, bulk_ks=ks, bulk_ipr=ipr, pass_a=ks <= 0.1, pass_b=ipr <= 3.0)


def test_gate_a_passes_lists_trained_passes_only_with_thresholds():
    th = {"8x8": dict(ks_q99=0.1, ipr_q99=3.0)}
    records = {
        "70m/seed0/step0": dict(matrices={"Q/0": _cell("Q", 0, 0.01, 2.0)}),  # untrained: ignored
        "70m/seed0/step1000": dict(matrices={"Q/0": _cell("Q", 0, 0.01, 2.0)}),  # before step 8000: ignored
        "410m/seed6/step72000": dict(matrices={"V/1": _cell("V", 1, 0.5, 2.0),
                                               "attention.dense/18": _cell("attention.dense", 18, 0.05, 4.0)}),
        "70m/seed2/step8000": dict(matrices={"K/3": _cell("K", 3, 0.1, 2.5)}),
    }
    rows = gate_a_passes(records, th)
    assert [(r["size"], r["seed"], r["step"], r["type"], r["layer"]) for r in rows] == [
        ("70m", 2, 8000, "K", 3), ("410m", 6, 72000, "attention.dense", 18)]
    assert rows[1] == dict(size="410m", seed=6, step=72000, type="attention.dense", layer=18, bulk_ks=0.05,
                           ks_threshold=0.1, bulk_ipr=4.0, ipr_threshold=3.0, pass_b=False)


def test_gate_a_passes_refuses_a_flag_inconsistent_with_the_threshold():
    cell = dict(_cell("Q", 0, 0.5, 2.0), pass_a=True)
    with pytest.raises(ValueError):
        gate_a_passes({"70m/seed1/step8000": dict(matrices={"Q/0": cell})}, {"8x8": dict(ks_q99=0.1, ipr_q99=3.0)})

"""Resumable threshold derivation (A9.2): an interrupted and resumed run is bit-identical."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import derive_regime_thresholds as D  # noqa: E402

M, N, REPS, SEED = 24, 48, 9, 7


def quiet(*a, **k):
    pass


def test_resumable_equals_the_original_simulation(tmp_path):
    ks0, ipr0 = D.simulate(M, N, REPS, np.random.default_rng(SEED))
    ks, ipr, _ = D.simulate_resumable(M, N, REPS, SEED, tmp_path / "c.json", every=2, log=quiet)
    assert np.array_equal(ks, ks0) and np.array_equal(ipr, ipr0)


@pytest.mark.parametrize("stops", [[1], [4], [3, 2], [2, 2, 2, 2]])
def test_interrupted_and_resumed_is_bit_identical(tmp_path, stops):
    ks0, ipr0, _ = D.simulate_resumable(M, N, REPS, SEED, tmp_path / "full.json", every=2, log=quiet)
    ckpt = tmp_path / "cut.json"
    for k in stops:
        with pytest.raises(D.Interrupted):
            D.simulate_resumable(M, N, REPS, SEED, ckpt, every=2, stop_after=k, log=quiet)
    ks, ipr, _ = D.simulate_resumable(M, N, REPS, SEED, ckpt, every=2, log=quiet)
    assert np.array_equal(ks, ks0) and np.array_equal(ipr, ipr0)
    assert json.loads(ckpt.read_text())["done"] == REPS


def test_fewer_reps_take_the_first_simulations_of_the_same_stream(tmp_path):
    ks0, ipr0 = D.simulate(M, N, 5, np.random.default_rng(SEED))
    ckpt = tmp_path / "c.json"
    D.simulate_resumable(M, N, REPS, SEED, ckpt, every=2, log=quiet)  # 9 done
    ks, ipr, _ = D.simulate_resumable(M, N, 5, SEED, ckpt, every=2, log=quiet)
    assert np.array_equal(ks, ks0) and np.array_equal(ipr, ipr0)


def test_resume_refuses_another_seed_or_other_threads(tmp_path, monkeypatch):
    ckpt = tmp_path / "c.json"
    with pytest.raises(D.Interrupted):
        D.simulate_resumable(M, N, REPS, SEED, ckpt, every=2, stop_after=2, log=quiet)
    with pytest.raises(ValueError, match="is for"):
        D.simulate_resumable(M, N, REPS, SEED + 1, ckpt, log=quiet)
    monkeypatch.setenv("OMP_NUM_THREADS", "3" if D.thread_settings()["OMP_NUM_THREADS"] != "3" else "4")
    with pytest.raises(ValueError, match="threads"):
        D.simulate_resumable(M, N, REPS, SEED, ckpt, log=quiet)


def test_only_and_merge_reproduce_a_full_run(tmp_path, monkeypatch):
    shapes = ["12x12", "12x30"]
    common = ["--shapes", *shapes, "--reps", "6", "--seed", "3", "--out", "regime_thresholds_t.json",
              "--out-dir", str(tmp_path / "full")]

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["derive_regime_thresholds.py", *common, *extra])
        D.main()

    run()
    full = json.loads((tmp_path / "full" / "regime_thresholds_t.json").read_text())
    parts = ["--parts-dir", str(tmp_path / "parts"), "--checkpoint-every", "2"]
    for s in shapes:
        run("--only", s, *parts)
    common[common.index("--out-dir") + 1] = str(tmp_path / "merged")
    run("--merge", *parts)
    merged = json.loads((tmp_path / "merged" / "regime_thresholds_t.json").read_text())
    drop = lambda d: {k: {kk: vv for kk, vv in v.items() if kk != "runtime_s"} for k, v in d["thresholds"].items()}
    assert drop(merged) == drop(full) and merged["settings"] == full["settings"]


def test_merge_refuses_a_missing_part(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["derive_regime_thresholds.py", "--shapes", "12x12", "--merge",
                                      "--parts-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="12x12"):
        D.main()


def test_merge_records_a_fallback_shape(tmp_path, monkeypatch):
    shapes = ["12x12", "12x30"]
    base = ["derive_regime_thresholds.py", "--shapes", *shapes, "--seed", "3", "--out", "regime_thresholds_t.json",
            "--parts-dir", str(tmp_path / "parts"), "--out-dir", str(tmp_path)]
    for s, reps in zip(shapes, ["6", "4"]):
        monkeypatch.setattr(sys, "argv", [*base, "--reps", reps, "--only", s])
        D.main()
    monkeypatch.setattr(sys, "argv", [*base, "--reps", "6", "--merge"])
    D.main()
    d = json.loads((tmp_path / "regime_thresholds_t.json").read_text())
    assert d["settings"]["fallback_shapes"] == ["12x30"] and d["thresholds"]["12x30"]["reps"] == 4
    assert "reps" not in d["thresholds"]["12x12"]

"""scripts/analyze_h5.py on synthetic per-window NLL files; no model or eval data."""
import json
import zlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_h5 as A  # noqa: E402

DEADLINE = A.DEADLINE


def test_bh_reject():
    assert A.bh_reject([0.01, 0.04, 0.03, 0.005], q=0.05).all()
    assert A.bh_reject([0.02, 0.03, 0.9], q=0.05).tolist() == [True, True, False]
    assert not A.bh_reject([0.5, 0.6], q=0.01).any()


def test_p_one_sided_bounds():
    idx = A.boot_index(200)
    assert A.p_one_sided(np.full(200, 0.1), idx) == pytest.approx(1 / 10_001)
    assert A.p_one_sided(np.full(200, -0.1), idx) == 1.0
    assert len(idx) == 10_000


def test_criterion_and_sanity_thresholds():
    assert A.meets_criterion(18, 36) and not A.meets_criterion(17, 36)
    assert A.meets_criterion(36, 72) and not A.meets_criterion(35, 72)
    assert A.sanity_passes(17, 36) and not A.sanity_passes(18, 36)


@pytest.mark.parametrize("meets,done,today,verdict", [
    ({"70m": True, "160m": False, "410m": True}, date(2026, 11, 20), date(2026, 11, 21), "holds"),
    ({"70m": True, "160m": False, "410m": False}, date(2026, 11, 20), date(2026, 11, 21), "fails"),
    ({"70m": True, "160m": True, "410m": None}, None, date(2026, 11, 1), "holds"),
    ({"70m": False, "160m": False, "410m": None}, None, date(2026, 11, 1), "fails"),
    ({"70m": True, "160m": False, "410m": None}, None, date(2026, 11, 1), "pending"),
    ({"70m": True, "160m": False, "410m": None}, None, date(2026, 11, 23), "fails"),
    ({"70m": True, "160m": True, "410m": False}, date(2026, 12, 1), date(2026, 12, 2), "holds"),
    ({"70m": False, "160m": True, "410m": True}, date(2026, 12, 1), date(2026, 12, 2), "fails"),
    ({"70m": None, "160m": True, "410m": True}, date(2026, 11, 1), date(2026, 11, 2), "pending"),
])
def test_cross_size_verdict(meets, done, today, verdict):
    assert A.cross_size_verdict(meets, done, today)[0] == verdict


@pytest.fixture
def one_layer(monkeypatch):
    monkeypatch.setattr(A, "REGISTERED_LAYERS", {"70m": 1, "160m": 1, "410m": 1})


def make_run(root, model, ckpt, d_bulk, d_sub, restricted=False, skip=None, time="2026-11-01T03:00:00"):
    """6 units (one layer); bulk and subspace shift the NLL by d_bulk and d_sub nats, isotropic by d_sub."""
    out = root / model / ckpt
    rng = np.random.default_rng(zlib.crc32(f"{model}/{ckpt}".encode()))
    base = 3 + rng.normal(0, 0.3, 200)
    (out).mkdir(parents=True)
    np.save(out / "baseline.npy", base)
    shift = dict(bulk=d_bulk, subspace=d_sub, isotropic=d_sub)
    for t in A.TYPES:
        for (x, j), f in A.unit_files(out, t, 0).items():
            if (t, x, j) == skip:
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, base + shift[x] + rng.normal(0, 0.01, 200))
    design = dict(draws=3, n_layers=1, restricted=restricted)
    (out / "manifest.json").write_text(json.dumps(dict(design=design, device="mps")))
    (out / "evals.jsonl").write_text(json.dumps(dict(file="baseline.npy", time=time)) + "\n")


def test_end_to_end_holds(tmp_path, one_layer):
    for m in ("70m", "160m"):
        make_run(tmp_path, m, "step0", 0.05, 0.05)
        make_run(tmp_path, m, "step143000", 0.3, 0.1)
    rep = A.analyze(tmp_path, ["70m", "160m", "410m"], today=date(2026, 11, 1))
    for m in ("70m", "160m"):
        assert rep["models"][m]["sanity"]["passed"]
        assert rep["models"][m]["step143000"]["n_significant"] == 6
    assert rep["verdict"]["verdict"] == "holds" and not rep["verdict"]["invalid"]
    unit = rep["models"]["70m"]["step143000"]["units"]["Q/L00"]
    assert unit["effect"]["bulk"]["rel_increase"] == pytest.approx(np.expm1(0.3), abs=0.01)
    assert len(unit["effect"]["bulk"]["draws"]) == 3


def test_failed_sanity_withholds_and_override_is_logged(tmp_path, one_layer, capsys):
    make_run(tmp_path, "70m", "step0", 0.3, 0.1)  # D > 0 at init: the check must fail
    make_run(tmp_path, "70m", "step143000", 0.3, 0.1)
    rep = A.analyze(tmp_path, ["70m"], today=date(2026, 11, 1))
    assert not rep["models"]["70m"]["sanity"]["passed"]
    assert rep["models"]["70m"]["step143000"].startswith("withheld")
    assert "WITHHELD" in capsys.readouterr().out
    assert not (tmp_path / "override_log.jsonl").exists()

    rep = A.analyze(tmp_path, ["70m"], override="debugging the QKV write-back", today=date(2026, 11, 1))
    assert rep["models"]["70m"]["step143000"]["invalid"] and rep["verdict"]["invalid"]
    log = [json.loads(line) for line in (tmp_path / "override_log.jsonl").read_text().splitlines()]
    assert log[-1]["reason"] == "debugging the QKV write-back"
    assert "INVALID" in capsys.readouterr().out


def test_incomplete_and_restricted_runs_do_not_count(tmp_path, one_layer):
    make_run(tmp_path, "70m", "step0", 0.05, 0.05)
    make_run(tmp_path, "70m", "step143000", 0.3, 0.1, skip=("K", "subspace", 2))
    make_run(tmp_path, "160m", "step0", 0.05, 0.05, restricted=True)
    rep = A.analyze(tmp_path, ["70m", "160m"], today=date(2026, 11, 1))
    assert rep["models"]["70m"]["step143000_status"].startswith("incomplete (54 of 55")
    assert rep["models"]["160m"]["step0_status"].startswith("not the registered design")
    assert rep["verdict"]["verdict"] == "pending"


def test_no_significant_effect_when_bulk_equals_subspace(tmp_path, one_layer):
    make_run(tmp_path, "70m", "step0", 0.05, 0.05)
    make_run(tmp_path, "70m", "step143000", 0.1, 0.1)
    rep = A.analyze(tmp_path, ["70m"], today=date(2026, 11, 1))
    assert rep["models"]["70m"]["step143000"]["n_significant"] <= 1
    assert not rep["models"]["70m"]["step143000"]["meets"]


def test_amendment5_verdict_failed_step0_counts_as_not_meeting(tmp_path, one_layer):
    # the A5.1 situation: 70M step-0 check fails, 160M passes it but misses the criterion
    make_run(tmp_path, "70m", "step0", 0.3, 0.1)
    make_run(tmp_path, "70m", "step143000", 0.3, 0.1)
    make_run(tmp_path, "160m", "step0", 0.05, 0.05)
    make_run(tmp_path, "160m", "step143000", 0.1, 0.1)
    rep = A.analyze(tmp_path, ["70m", "160m"], today=date(2026, 11, 1))
    v = rep["verdict"]
    assert v["verdict"] == "fails" and v["replication_only"] == ["410m"]
    assert v["inputs"]["70m"]["outcome"].startswith("withheld")
    assert v["inputs"]["70m"]["step0_n_significant"] == 6 and v["inputs"]["70m"]["step0_check"] == "failed"
    assert v["inputs"]["70m"]["step143000_n_significant"] is None
    assert v["inputs"]["160m"]["outcome"] == "not met" and v["inputs"]["160m"]["step0_check"] == "passed"
    # the A4.5 rule alone leaves it pending before the deadline (70M withheld)
    assert rep["verdict_a4_5"]["verdict"] == "pending"


def test_amendment5_verdict_withheld_fails_even_if_160m_meets(tmp_path, one_layer):
    make_run(tmp_path, "70m", "step0", 0.3, 0.1)
    make_run(tmp_path, "70m", "step143000", 0.3, 0.1)
    make_run(tmp_path, "160m", "step0", 0.05, 0.05)
    make_run(tmp_path, "160m", "step143000", 0.3, 0.1)
    assert A.analyze(tmp_path, ["70m", "160m"], today=date(2026, 11, 1))["verdict"]["verdict"] == "fails"


def test_per_model_reports_carry_both_step0_counts(tmp_path, one_layer):
    for m in ("70m", "160m"):
        make_run(tmp_path, m, "step0", 0.05, 0.05)
        make_run(tmp_path, m, "step143000", 0.3, 0.1)
    recs = A.per_model_reports(A.analyze(tmp_path, ["70m", "160m"], today=date(2026, 11, 1)))
    assert set(recs) == {"70m", "160m"}
    for m, rec in recs.items():
        assert rec["model"] == m and "sanity" in rec["results"]
        assert set(rec["verdict"]["inputs"]) == {"70m", "160m"}
        assert all(rec["verdict"]["inputs"][k]["step0_n_significant"] is not None for k in ("70m", "160m"))
    assert "models" not in recs["70m"]

"""h6_h7: the A9.5/A9.6 counts, undecided rules, consequences and the 4-of-5 kill, on synthetic records."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import extension_run as er  # noqa: E402
import h6_h7 as hh  # noqa: E402
import outputs  # noqa: E402
from derive_regime_thresholds import load_thresholds  # noqa: E402
from pythia import TYPES, shapes  # noqa: E402

AUDIT = json.loads(er.AUDIT.read_text())
META = json.loads(er.HF_META.read_text())
TH = load_thresholds()
LAYERS = {"1b": 16, "1.4b": 24, "2.8b": 32, "6.9b": 32, "12b": 36}


# medians of the cosine with step0 along a normal run (warmup keeps step512 and step1000 near 1)
NORMAL = {"step512": 0.99, "step1000": 0.97, "step36000": 0.25, "step72000": 0.18, "step143000": 0.16}
REVS = sorted(set(hh.H6_REVS + hh.H7_REVS) | {"step512", "step36000"})


def record(model, rev, ratio=2.0, edge=(), median=None, exact=()):
    """An ext_<model>_<rev>.json as extension_run writes it, with every matrix at `ratio` x its threshold."""
    cfg = META["pythia"][f"EleutherAI/pythia-{model}"]["config"]
    sq, rect = sorted(shapes(cfg), key=lambda s: int(s.split("x")[1]))
    sel = er.choose_files(model, rev, AUDIT, outputs.COMMITTED_DIR)
    cells = {}
    for t in TYPES:
        shape = sq if t in ("Q", "K", "V", "attention.dense") else rect
        thr = TH[shape]["ks_q99"]
        for i in range(LAYERS[model]):
            key = f"{t}/{i}"
            r = 1.0 if key in exact else ratio
            cells[key] = dict(type=t, layer=i, shape=shape, bulk_ks=r * thr, best_ks=r * thr, ks_threshold=thr,
                              sigma_ratio_at_grid_edge=key in edge)
    rec = dict(commit=sel["commit"], files=sel["sha256"], format=sel["format"],
               thresholds={s: TH[s] for s in (sq, rect)}, n_matrices=len(cells), matrices=cells)
    if rev in NORMAL:
        m = NORMAL[rev] if median is None else median
        rec["step0_cosine"] = dict(median=m, n=4 * LAYERS[model], above_threshold=m > 0.9)
    return rec


@pytest.fixture
def committed(tmp_path, monkeypatch):
    for f in ("format_check.json", "provenance_12b_step143000.json"):
        shutil.copyfile(outputs.COMMITTED_DIR / f, tmp_path / f)
    monkeypatch.setattr(outputs, "COMMITTED_DIR", tmp_path)

    def write(a93=None, overrides=None):
        a93, overrides = a93 or {}, overrides or {}
        for m in hh.MODELS:
            v = a93.get(m, "FAIL" if m == "2.8b" else "PASS")
            (tmp_path / f"step0_check_{m}.json").write_text(json.dumps(dict(verdict=v)))
        for m in er.COUNTED:
            for rev in REVS:
                kw = overrides.get((m, rev), {})
                if kw is None:
                    (tmp_path / f"ext_{m}_{rev}.json").unlink(missing_ok=True)
                    continue
                (tmp_path / f"ext_{m}_{rev}.json").write_text(json.dumps(record(m, rev, **kw)))
        return tmp_path
    return write


def test_all_failing_supports_both_with_2_8b_out(committed):
    res = hh.analyse(committed())
    assert res["H6"]["models_meeting"] == ["1b", "1.4b", "6.9b", "12b"] and res["H6"]["verdict"].startswith("SUPPORTED")
    assert res["H7"]["n_meeting"] == 4
    m = res["models"]["2.8b"]["H6"]
    assert not m["meets"] and any("A9.3" in r for r in m["not_meeting_reasons"])
    assert any("A9.10.3" in r for r in m["not_meeting_reasons"])
    assert res["models"]["12b"]["H6"]["n_fail"] == 216


def test_grid_edge_undecided_drops_1b_below_92_and_kills_h6(committed):
    edge = [f"Q/{i}" for i in range(5)]  # 96 - 5 = 91 < 92
    res = hh.analyse(committed(overrides={("1b", "step72000"): dict(edge=edge)}))
    h = res["models"]["1b"]["H6"]
    assert h["n_fail"] == 91 and h["n_undecided"] == 5 and not h["criterion_holds"] and not h["meets"]
    assert res["H6"]["n_meeting"] == 3 and res["H6"]["verdict"].startswith("FAILS")
    assert res["H7"]["n_meeting"] == 4  # the grid edge does not apply to H7


def test_exactly_the_required_count_meets(committed):
    edge = [f"Q/{i}" for i in range(4)]  # 92 of 96
    res = hh.analyse(committed(overrides={("1b", "step143000"): dict(edge=edge)}))
    assert res["models"]["1b"]["H6"]["n_fail"] == 92 and res["models"]["1b"]["H6"]["meets"]


def test_at_threshold_is_not_exceeding(committed):
    exact = [f"{t}/{i}" for t in TYPES for i in range(16)][:48]  # 48 of 96 at exactly the threshold
    res = hh.analyse(committed(overrides={("1b", "step1000"): dict(exact=exact)}))
    assert res["models"]["1b"]["H7"]["n_fail"] == 48 and not res["models"]["1b"]["H7"]["meets"]  # needs 49


def test_normal_warmup_is_not_a_restart(committed):
    res = hh.analyse(committed())  # step1000 at 0.97 after step512 at 0.98-0.99: above 0.9, but no jump
    for m in er.COUNTED:
        d = res["models"][m]["H7"]["restart_checks"]["step1000"]
        assert d["condition_i"] and not d["condition_ii"] and not d["restart"]
    assert res["H7"]["n_meeting"] == 4


def test_step1000_at_0_97_after_step512_at_0_98(committed):
    res = hh.analyse(committed(overrides={("1b", "step512"): dict(median=0.98), ("1b", "step1000"): dict(median=0.97)}))
    assert res["models"]["1b"]["H7"]["meets"]


def test_restart_at_step1000_removes_the_model_from_h7_only(committed):
    res = hh.analyse(committed(overrides={("6.9b", "step512"): dict(median=0.90),
                                          ("6.9b", "step1000"): dict(median=0.995)}))
    h7 = res["models"]["6.9b"]["H7"]
    assert h7["criterion_holds"] and not h7["meets"] and "restart at step1000" in h7["not_meeting_reasons"][0]
    assert res["models"]["6.9b"]["H6"]["meets"] and res["H7"]["verdict"].startswith("FAILS")


def test_a6_1_like_restart_at_an_h6_checkpoint(committed):
    res = hh.analyse(committed(overrides={("12b", "step143000"): dict(median=0.975)}))  # from step72000's 0.18
    assert not res["models"]["12b"]["H6"]["meets"] and res["models"]["12b"]["H7"]["meets"]
    assert res["models"]["12b"]["H6"]["restart_checks"]["step143000"]["restart"]


def test_exactly_0_05_above_and_exactly_0_9_are_not_restarts(committed):
    res = hh.analyse(committed(overrides={("1b", "step512"): dict(median=0.9), ("1b", "step1000"): dict(median=0.95),
                                          ("1.4b", "step36000"): dict(median=0.1), ("1.4b", "step72000"): dict(median=0.9)}))
    assert res["models"]["1b"]["H7"]["meets"] and res["models"]["1.4b"]["H6"]["meets"]


def test_missing_reference_record_refuses(committed):
    with pytest.raises(SystemExit, match="no committed record"):
        hh.analyse(committed(overrides={("1b", "step512"): None}))


def test_a93_failure_of_a_counted_model(committed):
    res = hh.analyse(committed(a93={"1.4b": "FAIL"}))
    assert not res["models"]["1.4b"]["H6"]["meets"] and not res["models"]["1.4b"]["H7"]["meets"]
    assert res["models"]["1.4b"]["H6"]["n_fail"] == 144  # still counted, descriptively
    assert res["H6"]["verdict"].startswith("FAILS")


def test_missing_counted_record_refuses(committed):
    with pytest.raises(SystemExit, match="no committed record"):
        hh.analyse(committed(overrides={("1.4b", "step72000"): None}))


def test_record_with_another_commit_refuses(committed):
    d = committed()
    p = d / "ext_1b_step1000.json"
    rec = json.loads(p.read_text())
    rec["commit"] = "0" * 40
    p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="pinned"):
        hh.analyse(d)


def test_fallback_ci_makes_h6_and_h7_matrices_undecided():
    c = dict(shape="5120x20480", best_ks=0.0101, bulk_ks=0.0101, ks_threshold=0.01, sigma_ratio_at_grid_edge=False)
    cis = {"5120x20480": (0.0098, 0.0103)}
    assert hh.undecided_reasons(c, "best_ks", cis, boundary=True) == ["fallback shape, statistic inside the threshold CI"]
    per, n = hh.count_h7(dict(matrices={"Q/0": c}), cis)
    assert n == 0 and per["Q/0"]["exceeds"] and per["Q/0"]["undecided"]
    assert hh.count_h7(dict(matrices={"Q/0": dict(c, bulk_ks=0.0104)}), cis)[1] == 1  # above the CI: decided


def test_fallback_cis_read_from_threshold_files(tmp_path):
    (tmp_path / "regime_thresholds_x.json").write_text(json.dumps(dict(
        settings=dict(fallback_shapes=["9x9"]),
        thresholds={"9x9": dict(ks_q99_ci95=[1, 2]), "8x8": dict(ks_q99_ci95=[3, 4], reps=500),
                    "7x7": dict(ks_q99_ci95=[5, 6])})))
    assert hh.fallback_cis(tmp_path) == {"9x9": (1, 2), "8x8": (3, 4)}
    assert hh.fallback_cis() == {}  # no committed shape used the fallback


def test_required_counts_match_the_preregistered_fractions():
    import math
    from step0_extension import N_MATRICES
    for m, n in N_MATRICES.items():
        assert hh.H6_REQUIRED[m] == math.ceil(0.95 * n)
        assert hh.H7_REQUIRED[m] == n // 2 + 1

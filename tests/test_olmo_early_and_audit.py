"""olmo_early (A9.7 (iv)) branch list and A9.10.2 file check; lfs_hash_audit; the 2.8B format-check settings."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import format_check as fc  # noqa: E402
import lfs_hash_audit as la  # noqa: E402
import olmo_early as oe  # noqa: E402
import outputs  # noqa: E402


def test_the_31_branches():
    revs = oe.revisions()
    assert len(revs) == 31 and revs[0] == "step1000-tokens2B" and revs[-1].startswith("step30000-")
    assert "step4500-tokens9B" in revs and not any(r.startswith("step0-") for r in revs)
    assert [oe.step(r) for r in revs] == sorted(oe.step(r) for r in revs)


def audit_with(rev, shared_with=None):
    a = {"branches": {oe.REPO: {
        rev: dict(commit="c1", files={"model-00001-of-00002.safetensors": dict(sha256="a"),
                                      "model-00002-of-00002.safetensors": dict(sha256="b")}),
        "step2000-tokens4B": dict(commit="c2", files={"model-00001-of-00002.safetensors": dict(sha256="x")}),
        "main": dict(commit="c3", files={"model-00001-of-00002.safetensors": dict(sha256="a")})}}}
    if shared_with:
        a["branches"][oe.REPO][shared_with] = dict(commit="c4", files={"model-00001-of-00002.safetensors": dict(sha256="a")})
    return a


def test_unique_shards_ignores_main_and_refuses_shared():
    rev = "step1000-tokens2B"
    assert oe.unique_shards(audit_with(rev), rev) == {"model-00001-of-00002.safetensors": "a",
                                                      "model-00002-of-00002.safetensors": "b"}
    with pytest.raises(SystemExit, match="not unique"):
        oe.unique_shards(audit_with(rev, shared_with="step9000-tokens18B"), rev)


def test_run_refuses_without_the_olmo_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(oe, "AUDIT", tmp_path / "missing.json")
    monkeypatch.setattr(outputs, "COMMITTED_DIR", tmp_path)  # the committed OLMo records would refuse first
    with pytest.raises(SystemExit, match="lfs_hash_audit.py"):
        oe.run("step1000-tokens2B", tmp_path)


def test_summarize_first_majority(tmp_path, monkeypatch):
    revs = oe.revisions()
    monkeypatch.setattr(oe, "revisions", lambda meta=None: revs)
    for j, r in enumerate(revs[:3]):
        pc = {t: dict(n=16, pass_a=16 - 9 * (j >= 1 and t == "q") - 8 * (j == 2), pass_a_best=0, pass_b=0)
              for t in oe.TYPES}
        pc["all"] = dict(n=112, pass_a=sum(v["pass_a"] for v in pc.values()), pass_a_best=0, pass_b=0)
        (tmp_path / f"olmo_early_{r}.json").write_text(json.dumps(dict(pass_counts=pc)))
    oe.summarize(tmp_path, tmp_path)
    s = json.loads((tmp_path / "summary_olmo_early.json").read_text())
    assert s["first_majority_failing_a"]["q"] == revs[1]  # 9 of 16 fail: more than half
    assert s["first_majority_failing_a"]["k"] is None      # 8 of 16 is not more than half
    assert len(s["missing"]) == 28


def test_shared_hashes_excludes_main():
    b = {"step1": dict(files={"w": dict(sha256="h")}), "main": dict(files={"w": dict(sha256="h")}),
         "step2": dict(files={"w": dict(sha256="g")}), "step3": dict(files={"w": dict(sha256="g")})}
    assert la.shared_hashes(b) == {"g": ["step2", "step3"]}


def test_2_8b_format_check_settings():
    spec = fc.CHECKS["2.8b"]
    sha, files, dtypes = fc.pinned_commit(spec)
    assert set(files) == set(fc.FILES) and dtypes == {"model.safetensors": {"F16": 388}}
    audit = json.loads(fc.AUDIT.read_text())["branches"][spec["repo"]]
    assert audit[spec["rev"]]["commit"] == sha
    assert fc.CHECKS["1b"]["out_names"] == fc.OUT_NAMES and fc.pinned_commit()[0] == fc.pinned_commit(fc.CHECKS["1b"])[0]


def test_2_8b_format_check_refuses_an_existing_result(tmp_path, monkeypatch):
    (tmp_path / "format_check_2.8b.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["format_check.py", "--model", "2.8b", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        fc.main()

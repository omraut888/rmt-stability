"""A9.10.2 provenance test on a synthetic hub: a weight random walk over 20 branches, with shared shard files."""
import hashlib
import json
import re
import shutil
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import outputs  # noqa: E402
import provenance_test as pt  # noqa: E402
import streaming  # noqa: E402
from pythia import load_layer  # noqa: E402

HIDDEN, HEADS, LAYERS, FF = 32, 4, 4, 128
REPO = "EleutherAI/pythia-test"
STEPS = [f"step{k * 1000}" for k in range(1, 21)]
TARGET = "step20000"
SHARDS = ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"]
Usage = namedtuple("Usage", "total used free")


def trajectory():
    """{branch: state dict}: a random walk, so near branches are close and far ones are not."""
    g = torch.Generator().manual_seed(0)
    names = {}
    for i in range(LAYERS):
        pre = f"gpt_neox.layers.{i}."
        names[pre + "attention.query_key_value.weight"] = (3 * HIDDEN, HIDDEN)
        names[pre + "attention.dense.weight"] = (HIDDEN, HIDDEN)
        names[pre + "mlp.dense_h_to_4h.weight"] = (FF, HIDDEN)
        names[pre + "mlp.dense_4h_to_h.weight"] = (HIDDEN, FF)
    names["gpt_neox.embed_in.weight"] = (10, HIDDEN)
    W = {n: torch.randn(*s, generator=g) for n, s in names.items()}
    out = {}
    for b in STEPS:
        W = {n: w + 0.03 * torch.randn(*w.shape, generator=g) for n, w in W.items()}
        out[b] = {n: w.half() for n, w in W.items()}
    return out


def shard_of(name):
    """Layers 0-1 in shard 1; layers 2-3 and embed_in in shard 2."""
    m = re.match(r"gpt_neox\.layers\.(\d+)\.", name)
    return SHARDS[0] if m and int(m.group(1)) < 2 else SHARDS[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Build the fake hub; `make(copies)` copies shard files between branches and returns the audit."""
    traj = trajectory()
    base = tmp_path / "hub"

    def make(copies=()):
        commits = {}
        for b in STEPS:
            commit = hashlib.sha1(b.encode()).hexdigest()
            d = base / commit
            d.mkdir(parents=True)
            wm = {n: shard_of(n) for n in traj[b]}
            for s in SHARDS:
                torch.save({n: t for n, t in traj[b].items() if wm[n] == s}, d / s)
            (d / pt.BIN_INDEX).write_text(json.dumps({"metadata": {}, "weight_map": wm}))
            commits[b] = commit
        for src, dst, shard in copies:  # the shard file at dst becomes a byte copy of src's
            shutil.copyfile(base / commits[src] / shard, base / commits[dst] / shard)
        branches = {b: dict(commit=c, files={s: dict(size=(base / c / s).stat().st_size, sha256=sha(base / c / s))
                                             for s in SHARDS}) for b, c in commits.items()}
        branches["main"] = dict(branches[TARGET])  # main mirrors the target, and is excluded
        return {"branches": {REPO: branches}}

    stream = tmp_path / "stream"
    monkeypatch.setattr(streaming, "STREAM_ROOT", stream)
    monkeypatch.setattr(streaming.shutil, "disk_usage", lambda p: Usage(0, 0, 10 ** 12))
    disk = []

    def plan(repo, rev, wanted):
        return rev, [(f, (base / rev / f).stat().st_size) for f in sorted(wanted)]

    def download(repo, f, revision, local_dir):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / revision / f, Path(local_dir) / f)
        disk.append(sorted(p.name for p in stream.rglob("*.bin")))

    monkeypatch.setattr(streaming, "plan", plan)
    monkeypatch.setattr(streaming, "hf_hub_download", download)
    monkeypatch.setattr(pt, "num_heads", lambda repo, commit: HEADS)
    return make, disk, base


def run(audit):
    return pt.run("test", TARGET, audit, log=lambda s: None)


def test_genuine_file_at_the_target_is_assigned_there(hub):
    make, disk, _ = hub
    audit = make([(TARGET, "step3000", SHARDS[0])])  # a stale copy of the final shard 1 sits at step3000
    rec = run(audit)
    f = rec["files"][SHARDS[0]]
    assert list(rec["files"]) == [SHARDS[0]] and f["carriers"] == ["step3000", TARGET]
    assert [n["branch"] for n in f["candidates"]["step3000"]["neighbours"]] == ["step2000", "step4000"]
    assert [n["branch"] for n in f["candidates"][TARGET]["neighbours"]] == ["step19000"]  # nothing above
    assert f["n_matrices"] == 2 * 4  # layers 0-1: Q, K, V and dense_h_to_4h
    assert f["candidates"][TARGET]["best_median_cosine"] > 0.99
    assert f["candidates"][TARGET]["d"] * 5 <= f["candidates"]["step3000"]["d"]
    assert f["assignment"]["genuine"] == TARGET and rec["verdict"] == "VALID"
    assert disk and all(len(on_disk) <= 1 for on_disk in disk)  # never two shards on disk (index fetches hold none)
    # the shared file is downloaded once, from the target; never from the other carrier
    assert rec["neighbour_shard_load_order"] == {"step2000": SHARDS[:1], "step4000": SHARDS[:1],
                                                 "step19000": SHARDS[:1]}


def test_stale_file_at_the_target_makes_it_invalid(hub):
    make, _, _ = hub
    rec = run(make([("step3000", TARGET, SHARDS[1])]))  # the target carries step3000's shard 2
    a = rec["files"][SHARDS[1]]["assignment"]
    assert a["genuine"] == "step3000" and rec["verdict"] == "INVALID"
    assert rec["files"][SHARDS[1]]["candidates"][TARGET]["d"] is not None  # recorded whatever the result


def test_ineligible_neighbour_is_not_replaced(hub):
    make, _, _ = hub
    # step2000 shares a file with step10000, so it is not an eligible neighbour of step3000
    audit = make([(TARGET, "step3000", SHARDS[0]), ("step2000", "step10000", SHARDS[1])])
    rec = run(audit)
    nbs = rec["files"][SHARDS[0]]["candidates"]["step3000"]["neighbours"]
    assert [(n["branch"], n["eligible"]) for n in nbs] == [("step2000", False), ("step4000", True)]
    assert "median_cosine" not in nbs[0]


def test_no_shared_file_refuses(hub):
    make, _, _ = hub
    with pytest.raises(SystemExit, match="does not apply"):
        run(make())


def test_hash_mismatch_stops_before_reading(hub):
    make, _, base = hub
    audit = make([(TARGET, "step3000", SHARDS[0])])
    audit["branches"][REPO][TARGET]["files"][SHARDS[0]]["sha256"] = "0" * 64
    audit["branches"][REPO]["step3000"]["files"][SHARDS[0]]["sha256"] = "0" * 64  # still shared
    with pytest.raises(RuntimeError, match="not the audited"):
        run(audit)


@pytest.mark.parametrize("best, genuine, reason", [
    ({"a": 0.9995, "b": 0.97, "c": 0.98}, "a", "hold"),
    ({"a": 0.985, "b": 0.90}, None, "(i) fails"),               # relative holds, absolute does not
    ({"a": 0.9995, "b": 0.998}, None, "(ii) fails"),            # d 5e-4 vs 2e-3: ratio 4 < 5
    ({"a": 0.9995, "b": 0.9975}, "a", "hold"),                  # ratio exactly 5 passes
    ({"a": 0.9995, "b": 0.9995}, None, "(ii) fails"),           # tie
    ({"a": 0.9995, "b": None}, None, "no eligible neighbour"),
])
def test_assign(best, genuine, reason):
    a = pt.assign(best)
    assert a["genuine"] == genuine and reason in a["reason"]


def test_neighbours_gap_nearest_and_end():
    br = {b: dict(files={"pytorch_model.bin": dict(sha256=b)}) for b in ["step1000", "step2000", "step5000", "step9000"]}
    br["main"] = dict(files={"pytorch_model.bin": dict(sha256="step9000")})
    occ = pt.occurrences(br)
    assert pt.neighbours(br, occ, "step2000") == [dict(branch="step1000", side="below", eligible=True),
                                                  dict(branch="step5000", side="above", eligible=True)]
    assert [n["branch"] for n in pt.neighbours(br, occ, "step9000")] == ["step5000"]
    assert pt.unique(br, occ, "step9000")  # main does not count


def test_restart_mats_match_load_layer():
    rng = np.random.default_rng(0)
    sd = {"gpt_neox.layers.0.attention.query_key_value.weight": rng.standard_normal((3 * HIDDEN, HIDDEN)),
          "gpt_neox.layers.0.attention.dense.weight": rng.standard_normal((HIDDEN, HIDDEN)),
          "gpt_neox.layers.0.mlp.dense_h_to_4h.weight": rng.standard_normal((FF, HIDDEN)),
          "gpt_neox.layers.0.mlp.dense_4h_to_h.weight": rng.standard_normal((HIDDEN, FF))}

    class F:
        def get_tensor(self, n):
            return sd[n]
    ref = load_layer(F(), 0, HEADS)
    got = {}
    for n, W in sd.items():
        got.update(pt.restart_mats(n, W, HEADS))
    assert set(got) == {"Q/0", "K/0", "V/0", "mlp.dense_h_to_4h/0"}
    for k, Y in got.items():
        assert np.array_equal(Y, ref[k.split("/")[0]])


def test_main_refuses_an_existing_result(tmp_path, monkeypatch):
    (tmp_path / pt.out_name("12b", "step143000")).write_text("{}")
    monkeypatch.setattr(sys, "argv", ["provenance_test.py", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        pt.main()


def test_audit_record_selects_the_12b_case():
    audit = json.loads(pt.AUDIT.read_text())
    br = audit["branches"]["EleutherAI/pythia-12b"]
    occ = pt.occurrences(br)
    shared = pt.shared_files(br, occ, "step143000")
    assert shared == {"pytorch_model-00001-of-00003.bin": ["step50000", "step58000", "step143000"],
                      "pytorch_model-00002-of-00003.bin": ["step50000", "step58000", "step143000"],
                      "pytorch_model-00003-of-00003.bin": ["step58000", "step143000"]}
    plan = {c: [(n["branch"], n["eligible"]) for n in pt.neighbours(br, occ, c)] for c in shared["pytorch_model-00001-of-00003.bin"]}
    assert plan == {"step50000": [("step49000", True), ("step51000", True)],
                    "step58000": [("step57000", True), ("step59000", True)],
                    "step143000": [("step142000", True)]}

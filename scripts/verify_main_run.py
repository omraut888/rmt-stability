"""Independent check of the counted ext_*.json and olmo_early_*.json records and their logs (A9.1-A9.11).

Run before committing the main-run records (A9.8 step 5). For each of the 36 counted records
(1B, 1.4B, 6.9B, 12B x nine checkpoints) and the 31 early-OLMo records, it checks:
  - the commit against hf_meta.json and the LFS audit, and the files against the A9.10.2 selection;
  - the thresholds, the matrix set, every pass flag against its statistic, and the pass counts;
  - the A9.11.2 restart cosines at step512, step1000, step36000, step72000 and step143000
    (restart-set size, recomputed median, reference sketch, embed_in), and the step0 A9.3 rerun;
  - each Slurm log: its task, header commit, logged hashes, output written, exit 0.
Prints PROBLEMS: 0 when everything holds. Reads only committed files; writes nothing.
"""
import json, math, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from derive_regime_thresholds import load_thresholds  # noqa
from extension_run import choose_files  # noqa
from restart_rule import COSINE_REVS, RESTART_TYPES  # noqa
import olmo_early as oe  # noqa
import numpy as np  # noqa

E = ROOT / "results/extension"
LOGS = E / "cluster_logs"
CODE = "9ba045d6736e89bb7d62e1c43507c48001123a87"
LAYERS = {"1b": 16, "1.4b": 24, "6.9b": 32, "12b": 36}
TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
REVS = ["step0", "step128", "step256", "step512", "step1000", "step8000", "step36000", "step72000", "step143000"]
ORDER = ["12b", "6.9b", "1.4b", "1b"]
audit = json.loads((E / "lfs_hash_audit.json").read_text())
oaudit = json.loads((E / "lfs_hash_audit_olmo.json").read_text())
meta = json.loads((E / "hf_meta.json").read_text()) if (E / "hf_meta.json").exists() else None
TH = load_thresholds()
problems, notes = [], defaultdict(list)


def bad(msg):
    problems.append(msg)


def check_cells(name, rec, types, layers):
    th = {s: TH[s] for s in rec["thresholds"]}
    if rec["thresholds"] != th:
        bad(f"{name}: thresholds differ from committed")
    want = {f"{t}/{i}" for t in types for i in range(layers)}
    if set(rec["matrices"]) != want or rec["n_matrices"] != len(want):
        bad(f"{name}: matrix set wrong ({len(rec['matrices'])} vs {len(want)})")
    counts = {t: dict(n=0, pass_a=0, pass_a_best=0, pass_b=0, grid_edge=0) for t in types}
    for k, c in rec["matrices"].items():
        t = th[c["shape"]]
        for f in ("bulk_ks", "best_ks", "bulk_ipr", "sigma_ratio"):
            if not math.isfinite(c[f]):
                bad(f"{name} {k}: {f} not finite")
        if c["ks_threshold"] != t["ks_q99"] or c["ipr_threshold"] != t["ipr_q99"]:
            bad(f"{name} {k}: per-matrix threshold differs")
        flags = (c["bulk_ks"] <= t["ks_q99"], c["best_ks"] <= t["ks_q99"], c["bulk_ipr"] <= t["ipr_q99"])
        if flags != (c["pass_a"], c["pass_a_best"], c["pass_b"]):
            bad(f"{name} {k}: flags do not follow from the statistics")
        n = counts[c["type"]]
        n["n"] += 1; n["pass_a"] += flags[0]; n["pass_a_best"] += flags[1]; n["pass_b"] += flags[2]
        n["grid_edge"] += c.get("sigma_ratio_at_grid_edge", False)
    for t in types:
        got = {k: rec["pass_counts"][t][k] for k in counts[t] if k in rec["pass_counts"][t]}
        if got != {k: counts[t][k] for k in got}:
            bad(f"{name}: pass_counts[{t}] {got} != recomputed {counts[t]}")


def read_log(path):
    txt = path.read_text()
    if not re.search(r"\nend \S+ exit 0\s*$", txt):
        bad(f"{path.name}: does not end with exit 0")
    for w in ("Traceback", "Error", "RuntimeError", " nan", "NaN", "refus", "DiskSpace"):
        if w in txt:
            notes["log words"].append(f"{path.name}: contains {w!r}")
    if not txt.startswith(f"commit {CODE}"):
        bad(f"{path.name}: header commit is not {CODE}")
    return txt, dict(re.findall(r"^(\S+): sha256 ([0-9a-f]{16})… = audit$", txt, re.M))


# ---- counted
for i in range(36):
    model, rev = ORDER[i // 9], REVS[i % 9]
    name = f"ext_{model}_{rev}.json"
    p = E / name
    if not p.exists():
        bad(f"missing {name}"); continue
    rec = json.loads(p.read_text())
    if rec["model"] != f"pythia-{model}" or rec["revision"] != rev or rec["role"] != "counted (H6, H7)":
        bad(f"{name}: identity {rec['model']} {rec['revision']} {rec['role']}")
    sel = choose_files(model, rev, audit, E)
    if rec["commit"] != sel["commit"] or rec["files"] != sel["sha256"] or rec["format"] != sel["format"] \
            or rec["selection"] != sel["how"]:
        bad(f"{name}: not the A9.10.2 selection {sel['how']}")
    if meta is not None:
        pin = meta["pythia"][f"EleutherAI/pythia-{model}"]["branches"][rev]["commit"]
        if rec["commit"] != pin:
            bad(f"{name}: commit not pinned")
    if rec["code_commit"] != CODE:
        bad(f"{name}: code commit {rec['code_commit']}")
    notes["selection"].append(f"{model} {rev}: {rec['format']} {len(rec['files'])} file(s), {rec['selection']}"
                              + (", resumed" if rec["resumed"] else ""))
    check_cells(name, rec, TYPES, LAYERS[model])
    # restart cosines
    sc = rec.get("step0_cosine")
    if rev in COSINE_REVS:
        if sc is None:
            bad(f"{name}: no step0_cosine"); continue
        rs = [v for k, v in sc["cosines"].items() if k.split("/")[0] in RESTART_TYPES]
        if len(rs) != 4 * LAYERS[model] or sc["n"] != len(rs) or list(sc["types"]) != list(RESTART_TYPES):
            bad(f"{name}: restart set size {len(rs)}")
        if abs(float(np.median(rs)) - sc["median"]) > 0:
            bad(f"{name}: median does not recompute")
        if sc["reference"] != f"step0_sketch_{model}.npz":
            bad(f"{name}: reference {sc['reference']}")
        if "gpt_neox.embed_in.weight" not in sc["cosines"] and sc.get("embed_in_cosine") is None:
            bad(f"{name}: no embed_in cosine")
    elif sc is not None:
        notes["cosine at other revs"].append(f"{name} has step0_cosine")
    if rev == "step0":
        a = rec["a93_rerun"]
        if not (a.get("sketch_equals_step0_extension") is True and a["max_abs_ks_diff_vs_committed"] == 0
                and a["n_ks_not_below_gate"] == 0):
            bad(f"{name}: a93_rerun {a}")
        notes["a93_rerun"].append(f"{model}: {a}")
    # log
    log = LOGS / f"rmt-ext-11850290_{i}.out"
    txt, hashes = read_log(log)
    if f"taskset counted task {i}: pythia-{model} {rev};" not in txt:
        bad(f"{log.name}: not the task for {model} {rev}")
    if f"wrote /projects/aiskunks/raut.om/rmt-stability/outputs/{name}" not in txt:
        bad(f"{log.name}: no write line for {name}")
    if set(hashes) != set(rec["files"]) or any(not rec["files"][f].startswith(h) for f, h in hashes.items()):
        bad(f"{log.name}: logged hashes {hashes} do not match record files")
    jm = re.search(r"job (\d+) array task (\d+)", txt)
    notes["jobids"].append((i, jm.group(1)))

# ---- OLMo
revs = oe.revisions()
otypes = sorted({c["type"] for c in json.loads((E / f"olmo_early_{revs[0]}.json").read_text())["matrices"].values()})
for i, rev in enumerate(revs):
    name = f"olmo_early_{rev}.json"
    p = E / name
    if not p.exists():
        bad(f"missing {name}"); continue
    rec = json.loads(p.read_text())
    if rec["revision"] != rev or rec["repo"] != oe.REPO:
        bad(f"{name}: identity")
    pin = (meta or {}).get("olmo", {}).get(oe.REPO, {}).get("early_branches", {}).get(rev, {}).get("commit")
    if rec["commit"] != oaudit["branches"][oe.REPO][rev]["commit"] or (pin and rec["commit"] != pin):
        bad(f"{name}: commit")
    if rec["files"] != oe.unique_shards(oaudit, rev):
        bad(f"{name}: files not the unique audited shards")
    if rec["code_commit"] != CODE:
        bad(f"{name}: code commit")
    check_cells(name, rec, otypes, 16)
    log = LOGS / f"rmt-olmo-early-11850291_{i}.out"
    txt, hashes = read_log(log)
    if f"{oe.REPO}@{rev}," not in txt or f"wrote /projects/aiskunks/raut.om/rmt-stability/outputs/{name}" not in txt:
        bad(f"{log.name}: not the log for {rev}")
    if set(hashes) != set(rec["files"]) or any(not rec["files"][f].startswith(h) for f, h in hashes.items()):
        bad(f"{log.name}: logged hashes do not match")

extra = sorted(set(x.name for x in E.glob("ext_*.json")) - {f"ext_{m}_{r}.json" for m in ORDER for r in REVS})
extra_o = sorted(set(x.name for x in E.glob("olmo_early_*.json")) - {f"olmo_early_{r}.json" for r in revs})
print("OLMo types", otypes, "revisions", len(revs))
print("unexpected files:", extra, extra_o)
for k, v in notes.items():
    print(f"\n[{k}]")
    for x in (v if k != "jobids" else [f"job ids: {sorted(set(j for _, j in v))[:3]}... {len(set(j for _, j in v))} distinct"]):
        print("  ", x)
print("\nPROBLEMS:", len(problems))
for x in problems:
    print("  ", x)

"""Early-OLMo regime check (A9.7 (iv)): exploratory and descriptive.

allenai/OLMo-1B-0724-hf at the 31 published step branches after step0 up to
step30000: every 1000 steps from step1000 to step30000, plus step4500. One
checkpoint per run (--revision), at the commit pinned in hf_meta.json
(olmo.early_branches).

Files (A9.10.2, "every remaining read"): the checkpoint's safetensors shards must
have hashes unique across all branches of the repository (main excluded), from
results/extension/lfs_hash_audit_olmo.json (scripts/lfs_hash_audit.py), and each
downloaded shard's SHA-256 must equal the audited one. A shared shard makes the
script refuse: it would need the provenance test first.

Per matrix (olmo_regime.matrices: q, k, v, o 2048 x 2048; gate, up, down
2048 x 8192 after orientation), the A4.6 (iii) statistics (bulk KS, bulk IPR, r,
excess kurtosis, (a) and (b) flags) plus the A3.2 best-case KS, through
extension_stats.matrix_record, with the existing 2048-shape thresholds.

--summarize reads the committed records and reports pass counts per type and
checkpoint, and the first checkpoint at which more than half the matrices fail
(a), per type and over all 112.

Outputs in --out-dir: olmo_early_<rev>.json (committed), olmo_early_<rev>_full.json
(singular values, not committed); summary_olmo_early.json with --summarize.
"""
import argparse
import json
import os
import re
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import outputs
from derive_regime_thresholds import load_thresholds, thread_settings
from extension_stats import matrix_record
from step0_extension import file_sha256

ROOT = Path(__file__).resolve().parents[1]
HF_META = ROOT / "results" / "extension" / "hf_meta.json"
AUDIT = ROOT / "results" / "extension" / "lfs_hash_audit_olmo.json"
REPO = "allenai/OLMo-1B-0724-hf"
SHAPES = ["2048x2048", "2048x8192"]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
N_MATRICES = 112


def step(branch):
    return int(re.match(r"step(\d+)", branch).group(1))


def revisions(meta=None):
    """The 31 A9.7 (iv) branches, by step: every branch after step0 up to step30000."""
    meta = meta or json.loads(HF_META.read_text())
    early = meta["olmo"][REPO]["early_branches"]
    revs = sorted((b for b in early if 0 < step(b) <= 30000), key=step)
    if len(revs) != 31:
        raise RuntimeError(f"{len(revs)} early branches, expected 31")
    return revs


def unique_shards(audit, rev):
    """{shard: sha256} at rev, or SystemExit if any weight file there is shared with another branch."""
    branches = audit["branches"][REPO]
    occ = {}
    for br, v in branches.items():
        if br == "main":
            continue
        for m in v["files"].values():
            occ.setdefault(m["sha256"], set()).add(br)
    files = {f: m["sha256"] for f, m in branches[rev]["files"].items() if f.endswith(".safetensors")}
    shared = {f: sorted(occ[h] - {rev}) for f, h in files.items() if occ[h] != {rev}}
    if shared or not files:
        raise SystemExit(f"{REPO}@{rev}: shards not unique to the branch {shared}; A9.10.2 needs a provenance "
                         "test first (none is implemented for OLMo)")
    return files


def type_counts(cells):
    out = {}
    for t in TYPES:
        cs = [c for c in cells.values() if c["type"] == t]
        out[t] = dict(n=len(cs), **{f: sum(c[f] for c in cs) for f in ("pass_a", "pass_a_best", "pass_b")})
    out["all"] = {k: sum(v[k] for v in out.values()) for k in ("n", "pass_a", "pass_a_best", "pass_b")}
    return out


def run(rev, out):
    names = [f"olmo_early_{rev}.json", f"olmo_early_{rev}_full.json"]
    outputs.refuse_existing(out, names)
    th = load_thresholds(SHAPES)
    meta = json.loads(HF_META.read_text())
    if rev not in revisions(meta):
        raise SystemExit(f"{rev} is not one of the 31 A9.7 (iv) branches")
    if not AUDIT.exists():
        raise SystemExit(f"no {AUDIT}: run scripts/lfs_hash_audit.py --repo {REPO} first (A9.10.2)")
    audit = json.loads(AUDIT.read_text())
    pinned = meta["olmo"][REPO]["early_branches"][rev]
    if audit["branches"][REPO][rev]["commit"] != pinned["commit"]:
        raise SystemExit(f"audit commit differs from the pinned {pinned['commit']}")
    shards = unique_shards(audit, rev)
    print(f"{REPO}@{rev}, commit {pinned['commit']}; shards {sorted(shards)} unique (A9.10.2); output {out}; "
          f"threads {thread_settings()}; host {socket.gethostname()}", flush=True)

    from olmo_regime import matrices, wanted
    from streaming import streamed
    t0 = time.time()
    cells, svs = {}, {}
    with streamed(REPO, pinned["commit"], wanted) as (folder, info):
        if info["sha"] != pinned["commit"]:
            raise RuntimeError(f"resolved commit {info['sha']} is not {pinned['commit']}")
        sizes = {f: (folder / f).stat().st_size for f in info["files"]}
        if sizes != pinned["files"]:
            raise RuntimeError(f"files {sizes} differ from hf_meta.json {pinned['files']}")
        for f, h in shards.items():
            got = file_sha256(folder / f)
            if got != h:
                raise RuntimeError(f"{f}: sha256 {got} is not the audited {h}")
            print(f"{f}: sha256 {got[:16]}… = audit", flush=True)
        for t, i, Y in matrices(folder):
            shape = f"{Y.shape[0]}x{Y.shape[1]}"
            c, s = matrix_record(Y, th[shape])
            cells[f"{t}/{i}"] = dict(type=t, layer=i, shape=shape, **c)
            svs[f"{t}/{i}"] = s.tolist()
            print(f"{rev} {t:<5} layer {i:2d} | bulk KS {c['bulk_ks']:.5f} ({'P' if c['pass_a'] else 'F'})"
                  f" | best {c['best_ks']:.5f} ({'P' if c['pass_a_best'] else 'F'}) | IPR {c['bulk_ipr']:.3f}"
                  f" ({'P' if c['pass_b'] else 'F'}) | r {c['r_tw99']:3d} | kurt {c['excess_kurtosis']:7.2f}", flush=True)
    if len(cells) != N_MATRICES:
        raise RuntimeError(f"{len(cells)} matrices, expected {N_MATRICES}")
    rec = dict(amendment="A9.7 (iv)", repo=REPO, revision=rev, commit=pinned["commit"], files=shards,
               thresholds=th, code_commit=os.environ.get("RMT_COMMIT"), host=socket.gethostname(),
               threads=thread_settings(), finished=datetime.now().isoformat(timespec="seconds"),
               runtime_s=round(time.time() - t0, 1), download_s=info["download_s"], n_matrices=len(cells),
               pass_counts=type_counts(cells))
    (out / names[1]).write_text(json.dumps(dict(rec, matrices=cells, singular_values=svs)))
    (out / names[0]).write_text(json.dumps(dict(rec, matrices=cells), indent=1))
    pc = rec["pass_counts"]
    print(f"\nsummary (OLMo-1B {rev})")
    for t in TYPES + ["all"]:
        print(f"  {t:<5} (a) {pc[t]['pass_a']:3d}/{pc[t]['n']}  best-case (a) {pc[t]['pass_a_best']:3d}/{pc[t]['n']}"
              f"  (b) {pc[t]['pass_b']:3d}/{pc[t]['n']}")
    print(f"wrote {out / names[0]}; total {time.time() - t0:.0f}s")


def summarize(committed, out):
    revs = revisions()
    recs = {r: json.loads((committed / f"olmo_early_{r}.json").read_text())
            for r in revs if (committed / f"olmo_early_{r}.json").exists()}
    missing = [r for r in revs if r not in recs]
    counts = {r: recs[r]["pass_counts"] for r in recs}

    def first_majority_fail(group):
        for r in revs:
            if r in counts:
                c = counts[r][group]
                if c["n"] - c["pass_a"] > c["n"] / 2:
                    return r
        return None
    res = dict(amendment="A9.7 (iv)", checkpoints=list(recs), missing=missing, pass_counts=counts,
               first_majority_failing_a={g: first_majority_fail(g) for g in TYPES + ["all"]},
               note="the step-0 copies of A7.1 affect the step0 reference only; step0 is not among these checkpoints")
    (out / "summary_olmo_early.json").write_text(json.dumps(res, indent=1))
    print(f"OLMo early checkpoints: {len(recs)} of 31 present; missing {missing}")
    print(f"{'checkpoint':<22}" + "".join(f"{t:>8}" for t in TYPES + ["all"]) + "   (pass (a) counts)")
    for r in recs:
        print(f"{r:<22}" + "".join(f"{counts[r][t]['pass_a']:>8}" for t in TYPES + ["all"]))
    print("first checkpoint at which more than half fail (a):", res["first_majority_failing_a"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--revision")
    g.add_argument("--task", type=int, help="array index 0-30 into the 31 branches, by step")
    g.add_argument("--summarize", action="store_true")
    outputs.add_out_dir(p)
    args = p.parse_args()
    out = outputs.out_dir(args.out_dir)
    if args.summarize:
        summarize(outputs.COMMITTED_DIR, out)
        return
    run(args.revision or revisions()[args.task], out)


if __name__ == "__main__":
    main()

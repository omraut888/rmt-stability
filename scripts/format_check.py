"""Format check (PREREGISTRATION.md, Amendment 9, A9.4), before any H6 or H7 data is read.

Pythia-1B at step36000, pinned to the commit in results/extension/hf_meta.json.
Downloads config.json, model.safetensors (F32) and pytorch_model.bin (fp16),
about 6.1 GB, through scripts/streaming.py (disk or budget check first; the
folder is deleted afterwards). Every one of the 96 matrices (pythia.load_layer:
Q, K, V per head, attention.dense, mlp.dense_h_to_4h, mlp.dense_4h_to_h, oriented
m <= n, float64) is computed from both files, with the existing code:

  bulk_ks      bulk KS at median sigma_hat           derive_regime_thresholds.bulk_ks
  best_ks      best-case KS of A3.2 (and sigma ratio, robustness_best_mp_fit.best_mp_fit
               bulk size, r at the optimum)
  bulk_ipr     bulk IPR                               derive_regime_thresholds.bulk_ipr
  r_tw99       TW99 outlier count                     stage1_gate_and_regime.spectrum
  pass_a, pass_a_best, pass_b   against the 2048 x 2048 and 2048 x 8192 thresholds
               (load_thresholds; refuses to start if one is missing)

plus the entry excess kurtosis and the singular values (full record only).

Reported: the largest absolute difference in bulk KS, best-case KS and bulk IPR,
the largest difference in r, and every matrix whose (a), best-case (a) or (b)
decision differs. Rule (A9.4): if any decision differs, the extension stops
(verdict STOP, exit code 2); otherwise the fp16 .bin files are used throughout
(verdict PASS, exit code 0).

--model 2.8b runs the same procedure for A9.10.2 ("checked as A9.4 checked
formats") on Pythia-2.8B step72000: model.safetensors (F16) against
pytorch_model.bin (fp16), both first checked to have hashes unique to the branch
(results/extension/lfs_hash_audit.json) and to match those hashes after download.
Outputs format_check_2.8b.json and format_check_2.8b_full.json; a PASS lets the
2.8B exploratory replication read the F16 sharded safetensors at step0 to step8000.

Outputs in --out-dir (scripts/outputs.py: $RMT_ROOT/outputs on the cluster, so
the repo checkout stays clean): format_check.json (committed to results/extension/:
per-matrix statistics from both files, the differences, the verdict) and
format_check_full.json (not committed: adds the singular values). The check runs
once: an existing format_check.json, in the output folder or committed, makes the
script refuse, so a result is never overwritten.
"""
import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import kurtosis

import outputs
from derive_regime_thresholds import bulk_ipr, bulk_ks, load_thresholds, thread_settings
from pythia import TYPES, BinCheckpoint, load_layer, shapes
from robustness_best_mp_fit import GRID, best_mp_fit
from stage1_gate_and_regime import spectrum

ROOT = Path(__file__).resolve().parents[1]
HF_META = ROOT / "results" / "extension" / "hf_meta.json"
OUT_NAMES = ["format_check.json", "format_check_full.json"]
REPO, REV = "EleutherAI/pythia-1b", "step36000"
FILES = ["config.json", "model.safetensors", "pytorch_model.bin"]
AUDIT = ROOT / "results" / "extension" / "lfs_hash_audit.json"
# --model 2.8b: the A9.10.2 check of the 2.8B F16 safetensors against its fp16 .bin, at step72000,
# the only 2.8B A9.1 branch where both formats have hashes unique to the branch (A9.10.1)
CHECKS = {
    "1b": dict(repo=REPO, rev=REV, out_names=OUT_NAMES, shapes=["2048x2048", "2048x8192"],
               dtypes={"safetensors": ["float32"], "bin": ["torch.float16"]}, audit_check=False,
               amendment="A9.4", label="Pythia-1B step36000: F32 safetensors vs fp16 .bin"),
    "2.8b": dict(repo="EleutherAI/pythia-2.8b", rev="step72000",
                 out_names=["format_check_2.8b.json", "format_check_2.8b_full.json"], shapes=["2560x2560", "2560x10240"],
                 dtypes={"safetensors": ["float16"], "bin": ["torch.float16"]}, audit_check=True,
                 amendment="A9.10.2 (as A9.4)", label="Pythia-2.8B step72000: F16 safetensors vs fp16 .bin"),
}
FORMATS = {"safetensors": "F32", "bin": "fp16"}
DIFF_STATS = ["bulk_ks", "best_ks", "bulk_ipr"]
FLAGS = ["pass_a", "pass_a_best", "pass_b"]


class Recorder:
    """get_tensor that records each tensor's stored dtype (to confirm F32 vs fp16)."""

    def __init__(self, f, dtype_of):
        self.f, self.dtype_of, self.dtypes = f, dtype_of, {}

    def get_tensor(self, name):
        x = self.f.get_tensor(name)
        self.dtypes[name] = self.dtype_of(self.f, name, x)
        return x


def open_formats(folder):
    """{format: Recorder} for model.safetensors and pytorch_model.bin in folder."""
    sf = safe_open(folder / "model.safetensors", "np")
    return {"safetensors": Recorder(sf, lambda f, n, x: str(x.dtype)),
            "bin": Recorder(BinCheckpoint(folder), lambda f, n, x: str(f._sd[n].dtype))}


def matrix_record(Y, th):
    """Every A9.4 statistic and pass flag for one oriented float64 matrix."""
    s = np.linalg.svd(Y, compute_uv=False)
    best, ratio, n_bulk, r_best = best_mp_fit(Y)
    cell = dict(bulk_ks=bulk_ks(Y), best_ks=best, sigma_ratio=ratio, n_bulk=n_bulk, r_at_best=r_best,
                bulk_ipr=bulk_ipr(Y), r_tw99=spectrum(Y)[2], excess_kurtosis=float(kurtosis(Y, axis=None)),
                ks_threshold=th["ks_q99"], ipr_threshold=th["ipr_q99"])
    cell.update(pass_a=bool(cell["bulk_ks"] <= th["ks_q99"]), pass_a_best=bool(best <= th["ks_q99"]),
                pass_b=bool(cell["bulk_ipr"] <= th["ipr_q99"]),
                sigma_ratio_at_grid_edge=bool(ratio <= GRID[0] or ratio >= GRID[-1]))
    return cell, s


def flags(c):
    """P or F for (a), best-case (a), (b), e.g. FFP."""
    return "".join("P" if c[x] else "F" for x in FLAGS)


def analyse(fmts, cfg, thresholds, layers=None, log=print):
    """{key: {format: record}} and {key: {format: singular values}} for every matrix."""
    cells, svs = {}, {}
    layers = range(cfg["num_hidden_layers"]) if layers is None else layers
    for i in layers:
        mats = {fmt: load_layer(f, i, cfg["num_attention_heads"]) for fmt, f in fmts.items()}
        for t in TYPES:
            key = f"{t}/{i}"
            shape = "x".join(map(str, mats["safetensors"][t].shape))
            assert all("x".join(map(str, m[t].shape)) == shape for m in mats.values()), key
            cells[key], svs[key] = dict(type=t, layer=i, shape=shape), {}
            for fmt, m in mats.items():
                cells[key][fmt], svs[key][fmt] = matrix_record(m[t], thresholds[shape])
            a, b = cells[key]["safetensors"], cells[key]["bin"]
            log(f"{t:<18} layer {i:2d} {shape:>9} | bulk KS {a['bulk_ks']:.6f} {b['bulk_ks']:.6f}"
                f" | best {a['best_ks']:.6f} {b['best_ks']:.6f} | IPR {a['bulk_ipr']:.4f} {b['bulk_ipr']:.4f}"
                f" | r {a['r_tw99']} {b['r_tw99']} | flags {flags(a)} {flags(b)}"
                f"{'' if all(a[x] == b[x] for x in FLAGS) else '  <-- DECISION DIFFERS'}")
        del mats
    return cells, svs


def compare(cells):
    """The A9.4 report: largest differences, differing decisions, verdict."""
    def diff(s):
        d = {k: abs(c["safetensors"][s] - c["bin"][s]) for k, c in cells.items()}
        k = max(d, key=d.get)
        return dict(max_abs=float(d[k]), at=k, safetensors=cells[k]["safetensors"][s], bin=cells[k]["bin"][s])

    report = {s: diff(s) for s in DIFF_STATS}
    report["r_tw99"] = diff("r_tw99")
    report["r_tw99"]["max_abs"] = int(report["r_tw99"]["max_abs"])
    report["r_tw99"]["n_matrices_differing"] = sum(c["safetensors"]["r_tw99"] != c["bin"]["r_tw99"]
                                                   for c in cells.values())
    differs = {x: sorted(k for k, c in cells.items() if c["safetensors"][x] != c["bin"][x]) for x in FLAGS}
    counts = {x: {fmt: sum(c[fmt][x] for c in cells.values()) for fmt in FORMATS} for x in FLAGS}
    edge = {fmt: sum(c[fmt]["sigma_ratio_at_grid_edge"] for c in cells.values()) for fmt in FORMATS}
    edge_differs = sorted(k for k, c in cells.items()
                          if c["safetensors"]["sigma_ratio_at_grid_edge"] != c["bin"]["sigma_ratio_at_grid_edge"])
    n_diff = sum(len(v) for v in differs.values())
    return dict(largest_differences=report, decisions_differing=differs, pass_counts=counts,
                n_matrices=len(cells), best_case_sigma_at_grid_edge=dict(counts=edge, differing=edge_differs),
                verdict="STOP" if n_diff else "PASS",
                rule=("A9.4: a gate decision differs between the files; the extension stops and the "
                      "difference is reported before anything else is read" if n_diff else
                      "A9.4: no gate decision differs; the fp16 .bin files are used throughout (A9.1)"))


def pinned_commit(spec=None):
    spec = spec or CHECKS["1b"]
    meta = json.loads(HF_META.read_text())["pythia"][spec["repo"]]["branches"][spec["rev"]]
    return meta["commit"], meta["files"], meta.get("safetensors_dtypes", {})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="1b", choices=list(CHECKS))
    outputs.add_out_dir(p)
    args = p.parse_args()
    spec = CHECKS[args.model]
    repo, rev = spec["repo"], spec["rev"]
    out = outputs.out_dir(args.out_dir)
    outputs.refuse_existing(out, spec["out_names"])
    out_path, full_path = (out / n for n in spec["out_names"])
    print(f"output folder {out}", flush=True)
    th_all = load_thresholds(spec["shapes"])  # refuses before any download if missing
    sha, meta_files, meta_dtypes = pinned_commit() if args.model == "1b" else pinned_commit(spec)
    audit_sha = None
    if spec["audit_check"]:  # A9.10.2: both files must have hashes unique to the branch
        from provenance_test import occurrences
        branches = json.loads(AUDIT.read_text())["branches"][repo]
        occ = occurrences(branches)
        br = branches[rev]
        if br["commit"] != sha:
            raise SystemExit(f"audit commit {br['commit']} is not the pinned {sha}")
        audit_sha = {f: br["files"][f]["sha256"] for f in FILES if f != "config.json"}
        shared = [f for f, h in audit_sha.items() if occ[h] != {rev}]
        if shared:
            raise SystemExit(f"{repo}@{rev}: {shared} not unique to the branch (A9.10.2)")
    print(f"{repo}@{rev}, pinned commit {sha}; threads {thread_settings()}; host {socket.gethostname()}",
          flush=True)

    from streaming import streamed  # imported here so the refusals above need no network
    t0 = time.time()
    with streamed(repo, sha, FILES) as (folder, info):
        if info["sha"] != sha:
            raise RuntimeError(f"resolved commit {info['sha']} is not the pinned {sha}")
        sizes = {f: (folder / f).stat().st_size for f in FILES}
        if sizes != meta_files:
            raise RuntimeError(f"file sizes {sizes} differ from hf_meta.json {meta_files}")
        if audit_sha is not None:
            from step0_extension import file_sha256
            for f, h in audit_sha.items():
                got = file_sha256(folder / f)
                if got != h:
                    raise RuntimeError(f"{f}: sha256 {got} is not the audited {h}")
                print(f"{f}: sha256 {got[:16]}… = audit", flush=True)
        cfg = json.loads((folder / "config.json").read_text())
        th = load_thresholds(list(shapes(cfg)))
        assert th == th_all, f"config shapes are not {spec['shapes']}"
        print(f"downloaded {info['bytes'] / 1e9:.2f} GB in {info['download_s']:.0f}s; "
              f"{cfg['num_hidden_layers']} layers, shapes {list(th)}", flush=True)
        print("columns: safetensors then bin; flags P/F = (a), best-case (a), (b)", flush=True)
        fmts = open_formats(folder)
        cells, svs = analyse(fmts, cfg, th, log=lambda s: print(s, flush=True))
        dtypes = {fmt: sorted(set(r.dtypes.values())) for fmt, r in fmts.items()}
    if dtypes != spec["dtypes"]:
        raise RuntimeError(f"unexpected stored dtypes {dtypes}")

    report = compare(cells)
    if args.model == "2.8b":  # what the verdict licenses here (A9.10.2, A9.10.3)
        report["rule"] = ("A9.10.2: no gate decision differs; the 2.8B F16 safetensors may be used where its .bin "
                          "is not unique (exploratory replication only)" if report["verdict"] == "PASS" else
                          "A9.10.2: a gate decision differs; the 2.8B F16 safetensors are not used")
    rec = dict(amendment=spec["amendment"], repo=repo, revision=rev, commit=sha, files=info["files"], bytes=info["bytes"],
               stored_dtypes=dtypes, hf_meta_safetensors_dtypes=meta_dtypes, thresholds=th,
               code_commit=os.environ.get("RMT_COMMIT"), host=socket.gethostname(), threads=thread_settings(),
               finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
               download_s=info["download_s"], **report, matrices=cells)
    full_path.write_text(json.dumps(dict(rec, singular_values={k: {f: s.tolist() for f, s in v.items()}
                                                                 for k, v in svs.items()})))
    out_path.write_text(json.dumps(rec, indent=1))

    print(f"\nsummary ({spec['amendment']} format check, {spec['label']})")
    print(f"stored dtypes {dtypes}; {report['n_matrices']} matrices")
    for s, d in report["largest_differences"].items():
        print(f"  {s:<9} largest |diff| {d['max_abs']:.3g} at {d['at']} "
              f"(safetensors {d['safetensors']:.6g}, bin {d['bin']:.6g})")
    print(f"  r_tw99 differs in {report['largest_differences']['r_tw99']['n_matrices_differing']} matrices")
    for x in FLAGS:
        c = report["pass_counts"][x]
        print(f"  {x:<12} passes: safetensors {c['safetensors']}, bin {c['bin']}; "
              f"differing decisions {len(report['decisions_differing'][x])} {report['decisions_differing'][x]}")
    e = report["best_case_sigma_at_grid_edge"]
    print(f"  best-case sigma at the grid edge: {e['counts']}, differing {e['differing']}")
    print(f"VERDICT {report['verdict']}: {report['rule']}")
    print(f"wrote {out_path} and {full_path}; total {time.time() - t0:.0f}s")
    sys.exit(0 if report["verdict"] == "PASS" else 2)


if __name__ == "__main__":
    main()

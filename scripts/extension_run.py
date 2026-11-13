"""Main extension run (A9.8 step 5): one Pythia model at one A9.1 checkpoint.

Models. Counted toward H6 and H7: 1b, 1.4b, 6.9b, 12b. Exploratory replication
only (A9.10.3), never counted: 2.8b.

Files (A9.10.2), chosen from results/extension/lfs_hash_audit.json before any
download:
  - the A9.1 fp16 pytorch_model*.bin, if every one has a hash unique across all
    branches (`main` excluded);
  - the 1B step0 .bin, shared with step1 only, which A9.10.2 accepts as step0's;
  - otherwise the .bin files, if the committed provenance_<model>_<rev>.json says
    VALID for this commit and assigns every shared file to this branch;
  - otherwise another published format at the branch whose files are all unique
    (sharded safetensors before the single model.safetensors). That needs a
    committed format_check_<model>.json with verdict PASS ("checked as A9.4
    checked formats");
  - otherwise the checkpoint is invalid and the script refuses.
The commit must equal hf_meta.json's pinned commit, and every downloaded file's
SHA-256 must equal the audit's LFS sha256 before it is read.

Per matrix (pythia.load_layer: Q, K, V per head, attention.dense,
mlp.dense_h_to_4h, mlp.dense_4h_to_h; oriented m <= n, float64), the A9.4
statistics through extension_stats.matrix_record: bulk KS, the A3.2 best-case
fit, bulk IPR, r, excess kurtosis, the (a), best-case (a) and (b) flags and the
grid-edge flag. These cover A9.7 (i), (ii) and (iii), and the H6 and H7 inputs.
At step0 the A9.3 statistics are added from the same singular values.

Cosines with step0 (A9.7 (v), A9.9, A9.11.2) at step512, step1000, step36000,
step72000 and step143000: every matrix's sketch cosine with its own step0, on the
step-0 sketch positions, and restart_rule.restart_check (median over Q, K, V and
mlp.dense_h_to_4h; embed_in descriptive). The A9.11.2 restart decision compares a
checkpoint's median with the previous analysed checkpoint's (step512 for step1000,
step36000 for step72000, step72000 for step143000), so it is made from the two
records by h6_h7.py and extension_summary.py, not here. The step0 reference is step0_sketch_<model>.npz from
step0_extension.py (A9.9) for the counted models. For 2.8b it is
ext_sketch_2.8b_step0.npz, written by this script's own 2.8b step0 run from the
verified sharded safetensors (A9.10.3), because the A9.3 2.8b step0 file is stale.
At step0 the script saves its own sketches, and for the counted models checks
they equal step0_extension's exactly (same file, same loader).

Resumable: the records are saved after every layer to ext_<model>_<rev>.partial.json
and a rerun at the same commit continues from there (the checkpoint is downloaded
again).

Outputs in --out-dir (scripts/outputs.py; $RMT_ROOT/outputs on the cluster):
  ext_<model>_<rev>.json        per-matrix statistics, counts, restart check (committed)
  ext_<model>_<rev>_full.json   adds every matrix's singular values (not committed)
  ext_sketch_<model>_step0.npz  step0 only: the step-0 sketches (not committed)
An existing output, in the folder or committed, makes the script refuse.
"""
import argparse
import json
import os
import re
import socket
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import outputs
from derive_regime_thresholds import load_thresholds, thread_settings
from extension_stats import matrix_record
from provenance_test import bin_names, occurrences, shared_files, step_of
from pythia import BIN_INDEX, TYPES, BinCheckpoint, load_layer, shapes
from restart_rule import COSINE_REVS, EMBED, restart_check, sketch_cosine
from step0_extension import N_MATRICES, file_sha256, sketch_positions

ROOT = Path(__file__).resolve().parents[1]
HF_META = ROOT / "results" / "extension" / "hf_meta.json"
AUDIT = ROOT / "results" / "extension" / "lfs_hash_audit.json"
COUNTED = ["1b", "1.4b", "6.9b", "12b"]
EXPLORATORY = ["2.8b"]
CHECKPOINTS = ["step0", "step128", "step256", "step512", "step1000", "step8000", "step36000", "step72000",
               "step143000"]
RESTART_REVS = ["step1000", "step72000", "step143000"]  # the H6/H7 checkpoints the rule decides
ST_INDEX = "model.safetensors.index.json"
ST_SINGLE = "model.safetensors"
_ST_SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")


# A9.10.2: "1B step0 = step1 ... the file is accepted as step0's"; only while it is shared with step1 alone
ACCEPTED_SHARED = {("1b", "step0"): dict(branches={"step0", "step1"},
                                         how="shared with step1 only; accepted as step0's (A9.10.2)")}


class InvalidCheckpoint(SystemExit):
    pass


def out_names(model, rev):
    names = [f"ext_{model}_{rev}.json", f"ext_{model}_{rev}_full.json"]
    return names + ([f"ext_sketch_{model}_step0.npz"] if rev == "step0" else [])


def partial_name(model, rev):
    return f"ext_{model}_{rev}.partial.json"


def committed_json(name, committed_dir=None):
    path = Path(committed_dir or outputs.COMMITTED_DIR) / name
    return json.loads(path.read_text()) if path.exists() else None


def choose_files(model, rev, audit, committed_dir=None):
    """A9.10.2: {format, files (weights), extra (config, index), how, commit, sha256} or InvalidCheckpoint."""
    repo = f"EleutherAI/pythia-{model}"
    branches = audit["branches"][repo]
    br = branches[rev]
    occ = occurrences(branches)
    files = br["files"]
    sha = {f: m["sha256"] for f, m in files.items()}
    is_unique = lambda names: bool(names) and all(occ[sha[f]] == {rev} for f in names)
    bins = bin_names(files)
    out = dict(commit=br["commit"], sha256=None)
    accepted = ACCEPTED_SHARED.get((model, rev))
    if is_unique(bins):
        out.update(format="bin", files=bins, how="unique (A9.10.2)")
    elif accepted and bins and all(occ[sha[f]] == accepted["branches"] for f in bins):
        out.update(format="bin", files=bins, how=accepted["how"])
    else:
        prov = committed_json(f"provenance_{model}_{rev}.json", committed_dir)
        shared = shared_files(branches, occ, rev)
        if (prov is not None and prov.get("verdict") == "VALID" and prov.get("commit") == br["commit"]
                and set(prov["files"]) == set(shared) and all(v["assigned_to_target"] for v in prov["files"].values())
                and all(f in shared or occ[sha[f]] == {rev} for f in bins)):
            out.update(format="bin", files=bins, how=f"provenance test VALID (provenance_{model}_{rev}.json)")
        else:
            shards = sorted(f for f in files if _ST_SHARD.fullmatch(f))
            single = [ST_SINGLE] if ST_SINGLE in files else []
            alt = next((c for c in (shards, single) if is_unique(c)), None)
            if alt is None:
                raise InvalidCheckpoint(f"{repo}@{rev}: no published format has hashes unique to the branch, and no "
                                        "VALID provenance test: the checkpoint is invalid (A9.10.2)")
            fc = committed_json(f"format_check_{model}.json", committed_dir)
            if fc is None or fc.get("verdict") != "PASS":
                raise SystemExit(f"{repo}@{rev}: the .bin is not unique, so {alt} would be used, which needs a "
                                 f"committed format_check_{model}.json with verdict PASS (A9.10.2)")
            out.update(format="safetensors", files=alt, how="alternative format, unique (A9.10.2)")
    out["sha256"] = {f: sha[f] for f in out["files"]}
    index = BIN_INDEX if out["format"] == "bin" else ST_INDEX
    out["extra"] = ["config.json"] + ([index] if len(out["files"]) > 1 else [])
    return out


class StCheckpoint:
    """get_tensor over a folder of safetensors files (one, or shards in model.safetensors.index.json)."""

    def __init__(self, folder):
        from safetensors import safe_open
        self.folder, self._open = Path(folder), safe_open
        index = self.folder / ST_INDEX
        self.weight_map = json.loads(index.read_text())["weight_map"] if index.exists() else None
        self._shard, self._f = None, None
        self.loads = []

    def get_tensor(self, name):
        shard = ST_SINGLE if self.weight_map is None else self.weight_map[name]
        if shard != self._shard:
            self._f = None
            self._f = self._open(self.folder / shard, "np")
            self._shard = shard
            self.loads.append(shard)
        return self._f.get_tensor(name)


def load_sketch(path):
    """({key: float64 sketch}, {shape: (rows, cols)}) from a step-0 sketch .npz."""
    z = np.load(path)
    labels = [str(x) for x in z["labels"]]
    values = {lab: z[f"m{j}"].astype(np.float64) for j, lab in enumerate(labels)}
    pos = {k[4:-5]: (z[k], z[f"pos_{k[4:-5]}_cols"]) for k in z.files if k.startswith("pos_") and k.endswith("_rows")}
    return values, pos


def save_sketch(path, keep, pos):
    """The step0_extension .npz layout: labels, m<j> float32 values, pos_<shape>_rows/cols."""
    np.savez_compressed(path, labels=np.array(list(keep)),
                        **{f"m{j}": v.astype(np.float32) for j, v in enumerate(keep.values())},
                        **{f"pos_{s}_rows": r for s, (r, _) in pos.items()},
                        **{f"pos_{s}_cols": c for s, (_, c) in pos.items()})


def reference_sketch_path(model, out):
    name = "ext_sketch_2.8b_step0.npz" if model in EXPLORATORY else f"step0_sketch_{model}.npz"
    return Path(out) / name


def pass_counts(cells):
    out = {}
    for t in TYPES:
        cs = [c for c in cells.values() if c["type"] == t]
        out[t] = dict(n=len(cs), **{f: sum(c[f] for c in cs) for f in ("pass_a", "pass_a_best", "pass_b")},
                      grid_edge=sum(c["sigma_ratio_at_grid_edge"] for c in cs))
    out["all"] = {k: sum(v[k] for v in out.values()) for k in ("n", "pass_a", "pass_a_best", "pass_b", "grid_edge")}
    return out


def analyse(ck, cfg, th, rev, ref, partial=None, save=None, log=print):
    """Per-matrix records, singular values, sketches (step0) and cosines (restart revisions), layer by layer."""
    st = partial or dict(done=[], cells={}, svs={}, sketch={}, cosines={})
    pos = {}
    for i in range(cfg["num_hidden_layers"]):
        if i in st["done"]:
            continue
        for t, Y in load_layer(ck, i, cfg["num_attention_heads"]).items():
            m, n = Y.shape
            shape, key = f"{m}x{n}", f"{t}/{i}"
            c, s = matrix_record(Y, th[shape], step0=rev == "step0")
            st["cells"][key] = dict(type=t, layer=i, shape=shape, **c)
            st["svs"][key] = s.tolist()
            if rev == "step0":
                pos.setdefault(shape, sketch_positions(m, n))
                st["sketch"][key] = Y[pos[shape]].astype(np.float32).tolist()
            if ref is not None:
                values, rpos = ref
                r, cc = rpos[shape]
                st["cosines"][key] = sketch_cosine(values[key], Y[r, cc])
            log(f"{rev} {t:<18} layer {i:2d} {shape:>11} | bulk KS {c['bulk_ks']:.5f} ({'P' if c['pass_a'] else 'F'})"
                f" | best {c['best_ks']:.5f} ({'P' if c['pass_a_best'] else 'F'}) at {c['sigma_ratio']:.3f}"
                f"{' EDGE' if c['sigma_ratio_at_grid_edge'] else ''} | IPR {c['bulk_ipr']:.3f}"
                f" ({'P' if c['pass_b'] else 'F'}) | r {c['r_tw99']:3d} | kurt {c['excess_kurtosis']:7.3f}"
                + (f" | cos0 {st['cosines'][key]:.4f}" if ref is not None else ""))
        st["done"].append(i)
        if save is not None:
            save(st)
    return st


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=COUNTED + EXPLORATORY)
    p.add_argument("--revision", required=True, choices=CHECKPOINTS)
    outputs.add_out_dir(p)
    args = p.parse_args()
    model, rev = args.model, args.revision
    out = outputs.out_dir(args.out_dir)
    names = out_names(model, rev)
    outputs.refuse_existing(out, names)
    fc = committed_json("format_check.json")
    if fc is None or fc["verdict"] != "PASS":
        raise SystemExit("the A9.4 format check must be committed with verdict PASS (A9.8)")
    a93 = committed_json(f"step0_check_{model}.json")
    if a93 is None:
        raise SystemExit(f"no committed step0_check_{model}.json: the A9.3 step-0 checks come first (A9.8 step 4)")
    repo = f"EleutherAI/pythia-{model}"
    meta = json.loads(HF_META.read_text())["pythia"][repo]
    th = load_thresholds(list(shapes(meta["config"])))  # refuses if a shape's threshold is missing (A9.2)
    audit = json.loads(AUDIT.read_text())
    sel = choose_files(model, rev, audit)
    if sel["commit"] != meta["branches"][rev]["commit"]:
        raise SystemExit(f"audit commit {sel['commit']} is not hf_meta.json's pinned {meta['branches'][rev]['commit']}")
    ref = None
    if rev in COSINE_REVS:
        rp = reference_sketch_path(model, out)
        if not rp.exists():
            raise SystemExit(f"no step-0 sketch {rp}: needed for the cosines with step0 (A9.7 (v), A9.11.2)")
        ref = load_sketch(rp)
    role = "counted (H6, H7)" if model in COUNTED else "exploratory replication only (A9.10.3)"
    print(f"{repo}@{rev} [{role}], commit {sel['commit']}; {sel['format']} {sel['files']} ({sel['how']}); "
          f"output {out}; threads {thread_settings()}; host {socket.gethostname()}", flush=True)

    ppath = out / partial_name(model, rev)
    partial = None
    if ppath.exists():
        partial = json.loads(ppath.read_text())
        if partial.get("commit") != sel["commit"]:
            raise SystemExit(f"{ppath} is for commit {partial.get('commit')}, not {sel['commit']}")
        print(f"resuming after layers {partial['done']}", flush=True)

    def save(st):
        ppath.write_text(json.dumps(dict(st, commit=sel["commit"])))

    from streaming import streamed  # imported here so the refusals above need no network
    t0 = time.time()
    with streamed(repo, sel["commit"], set(sel["files"] + sel["extra"])) as (folder, info):
        if info["sha"] != sel["commit"]:
            raise RuntimeError(f"resolved commit {info['sha']} is not {sel['commit']}")
        for f in sel["files"]:
            h = file_sha256(folder / f)
            if h != sel["sha256"][f]:
                raise RuntimeError(f"{f}: sha256 {h} is not the audited {sel['sha256'][f]}")
            print(f"{f}: sha256 {h[:16]}… = audit", flush=True)
        cfg = json.loads((folder / "config.json").read_text())
        if shapes(cfg) != shapes(meta["config"]):
            raise RuntimeError(f"config shapes {shapes(cfg)} differ from hf_meta.json")
        ck = BinCheckpoint(folder) if sel["format"] == "bin" else StCheckpoint(folder)
        st = analyse(ck, cfg, th, rev, ref, partial, save, log=lambda s: print(s, flush=True))
        embed_cos = None
        if ref is not None and EMBED in ref[0]:
            E = np.asarray(ck.get_tensor(EMBED), np.float64)
            r, c = ref[1]["x".join(map(str, E.shape))]
            embed_cos = sketch_cosine(ref[0][EMBED], E[r, c])
        embed_sketch = None
        if rev == "step0":
            E = np.asarray(ck.get_tensor(EMBED), np.float64)
            ep = sketch_positions(*E.shape)
            embed_sketch = ("x".join(map(str, E.shape)), ep, E[ep])
        loads = ck.loads
    cells = st["cells"]
    if len(cells) != N_MATRICES[model]:
        raise RuntimeError(f"{len(cells)} matrices, expected {N_MATRICES[model]}")

    rec = dict(amendment="A9.7 (i)-(iii), (v); H6/H7 inputs", model=f"pythia-{model}", role=role, repo=repo,
               revision=rev, commit=sel["commit"], format=sel["format"], files=sel["sha256"], selection=sel["how"],
               thresholds={s: th[s] for s in th}, code_commit=os.environ.get("RMT_COMMIT"),
               host=socket.gethostname(), threads=thread_settings(),
               finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
               download_s=info["download_s"], shard_load_order=loads, resumed=partial is not None,
               n_matrices=len(cells), pass_counts=pass_counts(cells))
    if ref is not None:
        cos = dict(st["cosines"], **({EMBED: embed_cos} if embed_cos is not None else {}))
        rec["step0_cosine"] = dict(restart_check(cos, cfg["num_hidden_layers"]),
                                   reference=reference_sketch_path(model, out).name, cosines=cos)
    if rev == "step0":
        keep = {k: np.asarray(v, np.float32) for k, v in st["sketch"].items()}
        spos = {s: sketch_positions(*map(int, s.split("x"))) for s in {c["shape"] for c in cells.values()}}
        eshape, ep, ev = embed_sketch
        keep[EMBED] = ev.astype(np.float32)
        spos[eshape] = ep
        save_sketch(out / names[2], keep, spos)
        rec["a93_rerun"] = dict(max_ks=max(c["a93_ks"] for c in cells.values()),
                                n_ks_not_below_gate=sum(not c["a93_ks_pass"] for c in cells.values()),
                                n_with_outlier=sum(c["a93_n_above_tw99"] >= 1 for c in cells.values()))
        if model in COUNTED:  # same file and loader as step0_extension: the sketches must be identical
            a93_path = out / f"step0_sketch_{model}.npz"
            if a93_path.exists():
                old, _ = load_sketch(a93_path)
                same = set(old) == set(keep) and all(np.array_equal(old[k].astype(np.float32), keep[k]) for k in old)
                rec["a93_rerun"]["sketch_equals_step0_extension"] = bool(same)
                if not same:
                    raise RuntimeError(f"step0 sketches differ from {a93_path}: the loader or file changed")
            committed = {k: v["ks"] for k, v in a93["matrices"].items()}
            rec["a93_rerun"]["max_abs_ks_diff_vs_committed"] = max(abs(committed[k] - cells[k]["a93_ks"]) for k in cells)
    (out / names[1]).write_text(json.dumps(dict(rec, matrices=cells, singular_values=st["svs"])))
    (out / names[0]).write_text(json.dumps(dict(rec, matrices=cells), indent=1))
    ppath.unlink(missing_ok=True)

    pc = rec["pass_counts"]
    print(f"\nsummary (pythia-{model} {rev}, {role})")
    for t in TYPES + ["all"]:
        v = pc[t]
        print(f"  {t:<18} (a) {v['pass_a']:3d}/{v['n']}  best-case (a) {v['pass_a_best']:3d}/{v['n']}"
              f"  (b) {v['pass_b']:3d}/{v['n']}  sigma at grid edge {v['grid_edge']}")
    if "step0_cosine" in rec:
        r = rec["step0_cosine"]
        print(f"  cosine with own step0: median {r['median']:.4f} over {r['n']} matrices "
              f"({'above' if r['above_threshold'] else 'not above'} {r['threshold']}); embed_in {r['embed_in_cosine']}; "
              "the A9.11.2 restart decision also needs the previous checkpoint's median (h6_h7.py)")
    if rev == "step0":
        print(f"  A9.3 rerun: {rec['a93_rerun']}")
    print(f"wrote {', '.join(str(out / n) for n in names)}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

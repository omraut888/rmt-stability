"""Step 0 of one Amendment 9 Pythia model: the A9.3 instrument check and the A9.7 (v) integrity hashing.

Step 4 of A9.8's order; refuses to start unless the A9.4 format check is
committed with verdict PASS. One model per run (--model 1b, 1.4b, 2.8b, 6.9b or
12b). The step0 branch is downloaded at the commit pinned in
results/extension/hf_meta.json (config.json and the fp16 pytorch_model*.bin
files, A9.1) through scripts/streaming.py, checked, analysed and deleted.

Files. The commit and every file size must equal hf_meta.json; the SHA-256 of
every .bin file is compared with the LFS sha256 the Hub lists for that commit.

A9.3 instrument check, on every matrix (pythia.load_layer through
BinCheckpoint: Q, K, V per head, attention.dense, mlp.dense_h_to_4h,
mlp.dense_4h_to_h; oriented m <= n, float64), as A2.1 (stage1 step0_gate):
  ks            KS distance of the full median-normalised spectrum to MP
  n_above_tw99  number of normalised squared singular values above TW99
  ks_over_a     ks divided by the shape's (a) threshold (reported, not part of the rule)
  Rule: every matrix has ks < 0.02, and the number of matrices with
  n_above_tw99 >= 1 is at most the binomial 99th percentile at 1% per matrix:
  4 of 96 (1B), 5 of 144 (1.4B), 6 of 192 (2.8B, 6.9B), 6 of 216 (12B).
  Verdict PASS or FAIL; a FAIL means the model counts as not meeting H6 and H7.

A9.7 (v) integrity at step0:
  - every tensor in the checkpoint: dtype, shape and SHA-256 of its raw bytes;
    groups of tensors with identical bytes (2-D weights and 1-D tensors listed
    separately: at initialisation biases and norm weights are expected to repeat);
  - every analysed matrix: SHA-256 of the float64 matrix, and groups of equal ones
    (Q, K and V are split from one stored tensor, so they are hashed after loading);
  - scaled copies: on a fixed sketch of 200,000 entry positions per shape
    (positions = np.random.default_rng(0).integers(0, m, 200000), then (0, n), a
    generator per shape), the correlation of every pair of same-shape matrices,
    square ones also against the transposes of the others, as in A7.1
    (olmo_tensor_hashes: |corr| > 0.99 is a scaled copy, with its scale and largest
    residual; 0.02 < |corr| <= 0.99 is reported with its median ratio and the share
    of positions where a == c b to 1e-6 of max |a|).
  A copy is reported and changes no count. The step-0 sketches of every matrix and
  of embed_in are saved, so the A9.7 (v) restart check can later compute each
  matrix's cosine with its own step0 on the same positions (A9.9: one generator
  per shape; the median is over Q, K, V and mlp.dense_h_to_4h, see restart_rule.py;
  embed_in's cosine is descriptive).

Outputs in --out-dir (scripts/outputs.py; $RMT_ROOT/outputs on the cluster):
  step0_check_<model>.json        A9.3: per-matrix statistics, counts, verdict (committed)
  integrity_step0_<model>.json    A9.7 (v): hashes, copy groups, scaled copies (committed)
  step0_check_<model>_full.json   adds every matrix's singular values (not committed)
  step0_sketch_<model>.npz        step-0 sketch values and positions (not committed)
An existing output, in the folder or committed, makes the script refuse.
"""
import argparse
import hashlib
import json
import os
import socket
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import outputs
from derive_regime_thresholds import _normalised_sq_sv, load_thresholds, thread_settings
from olmo_tensor_hashes import COPY_CORR, NOISE_CORR, SKETCH
from pythia import BIN_INDEX, BIN_SINGLE, TYPES, BinCheckpoint, bin_files, load_layer, shapes
from rmt.mp import ks_vs_mp
from rmt.spiked import tw_edge_threshold
from stage1_gate_and_regime import GATE_KS

ROOT = Path(__file__).resolve().parents[1]
HF_META = ROOT / "results" / "extension" / "hf_meta.json"
REV = "step0"
OUTLIER_LIMIT = {"1b": 4, "1.4b": 5, "2.8b": 6, "6.9b": 6, "12b": 6}  # A9.3
N_MATRICES = {"1b": 96, "1.4b": 144, "2.8b": 192, "6.9b": 192, "12b": 216}
EMBED = "gpt_neox.embed_in.weight"


def out_names(model):
    return [f"step0_check_{model}.json", f"integrity_step0_{model}.json",
            f"step0_check_{model}_full.json", f"step0_sketch_{model}.npz"]


def require_format_check(committed_dir=None):
    """A9.8 order: the A9.4 format check must be committed with verdict PASS."""
    path = Path(committed_dir or outputs.COMMITTED_DIR) / "format_check.json"
    if not path.exists():
        raise SystemExit(f"no {path}: the A9.4 format check comes first (A9.8)")
    verdict = json.loads(path.read_text())["verdict"]
    if verdict != "PASS":
        raise SystemExit(f"the A9.4 format check says {verdict}: the extension stops (A9.4)")


def pinned(model):
    """(repo, commit, {file: size}) of step0 from hf_meta.json: config.json and the .bin files."""
    repo = f"EleutherAI/pythia-{model}"
    b = json.loads(HF_META.read_text())["pythia"][repo]["branches"][REV]
    return repo, b["commit"], {f: s for f, s in b["files"].items() if bin_files(f)}


def lfs_sha256(repo, commit, files):
    """{file: LFS sha256} the Hub lists for these files at this commit (None if not LFS)."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=commit, files_metadata=True)
    out = {}
    for s in info.siblings:
        if s.rfilename in files:
            lfs = s.lfs
            out[s.rfilename] = None if lfs is None else (lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256)
    return out


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_names(folder):
    folder = Path(folder)
    if (folder / BIN_INDEX).exists():
        return sorted(set(json.loads((folder / BIN_INDEX).read_text())["weight_map"].values()))
    return [BIN_SINGLE]


def raw_sha(t):
    """SHA-256 of a torch tensor's raw bytes as stored."""
    import torch
    b = t.reshape(-1).contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(b)).hexdigest()


def tensor_records(folder):
    """({name: dtype, shape, sha256, shard}, embed_in as float64 or None), one shard in memory at a time."""
    import torch
    recs, embed = {}, None
    for shard in shard_names(folder):
        sd = torch.load(Path(folder) / shard, map_location="cpu", weights_only=True, mmap=True)
        for name, t in sd.items():
            recs[name] = dict(dtype=str(t.dtype).removeprefix("torch."), shape=list(t.shape), sha256=raw_sha(t),
                              shard=shard)
            if name == EMBED:
                embed = t.float().numpy().astype(np.float64)
        del sd
    return recs, embed


def groups(by_key):
    """[[keys with equal value], ...] for values shared by more than one key."""
    inv = defaultdict(list)
    for k, h in by_key.items():
        inv[h].append(k)
    return sorted(sorted(v) for v in inv.values() if len(v) > 1)


def sketch_positions(m, n):
    """The fixed sketch for an m x n matrix: one generator per shape, seeded 0."""
    rng = np.random.default_rng(0)
    return rng.integers(0, m, SKETCH), rng.integers(0, n, SKETCH)


def step0_stats(Y, th):
    """A9.3 statistics of one oriented float64 matrix, and its singular values."""
    m, n = Y.shape
    s = np.linalg.svd(Y, compute_uv=False)
    lam = _normalised_sq_sv(s, m, n)  # = stage1_gate_and_regime.spectrum
    r = int(np.sum(lam > tw_edge_threshold(m, n, 0.99)))
    ks = ks_vs_mp(lam, m / n)
    return dict(ks=ks, n_above_tw99=r, ks_over_a=ks / th["ks_q99"], ks_pass=bool(ks < GATE_KS)), s


def scaled_copies(sketches):
    """Scaled and partial copies among same-shape sketches, as olmo_tensor_hashes.scaled_copies."""
    pairs, others, max_other, constant = [], [], 0.0, []
    for shape, sk in sketches.items():
        labs = sorted(sk)
        Z = np.stack([sk[lab] for lab in labs])
        sd = Z.std(1)
        constant += [lab for lab, v in zip(labs, sd) if v == 0]
        Zc = (Z - Z.mean(1, keepdims=True)) / np.where(sd == 0, 1, sd)[:, None]
        C = Zc @ Zc.T / Z.shape[1]
        for a in range(len(labs)):
            for b in range(a + 1, len(labs)):
                la, lb = labs[a], labs[b]
                if la.split("^")[0] == lb.split("^")[0] or (la.endswith("^T") and lb.endswith("^T")):
                    continue  # a matrix with its own transpose; or both transposed (same as neither)
                if sd[a] == 0 or sd[b] == 0:
                    continue
                r = float(C[a, b])
                if abs(r) > COPY_CORR:
                    c = float(sk[la] @ sk[lb] / (sk[lb] @ sk[lb]))
                    resid = float(np.abs(sk[la] - c * sk[lb]).max() / np.abs(sk[la]).max())
                    pairs.append(dict(a=la, b=lb, shape=shape, corr=r, scale=c, max_rel_residual=resid))
                else:
                    max_other = max(max_other, abs(r))
                    if abs(r) > NOISE_CORR:  # partial copy: share of positions where a == c b
                        ratio = sk[la] / np.where(sk[lb] == 0, np.nan, sk[lb])
                        c = float(np.nanmedian(ratio))
                        others.append(dict(a=la, b=lb, shape=shape, corr=r, scale=c, shared_fraction=float(np.mean(
                            np.abs(sk[la] - c * sk[lb]) <= 1e-6 * np.abs(sk[la]).max()))))
    return dict(sketch=SKETCH, copy_corr=COPY_CORR, noise_corr=NOISE_CORR,
                scaled_copies=sorted(pairs, key=lambda p: (p["b"], p["a"])),
                partial_or_correlated=sorted(others, key=lambda p: -abs(p["corr"])),
                max_abs_corr_other_pairs=max_other, constant_sketches=sorted(constant))


def analyse(folder, cfg, th, log=print):
    """Per-matrix A9.3 records, singular values, matrix hashes and sketches."""
    ck = BinCheckpoint(folder)
    cells, svs, mhash = {}, {}, {}
    sketches, keep = defaultdict(dict), {}
    pos = {}
    for i in range(cfg["num_hidden_layers"]):
        for t, Y in load_layer(ck, i, cfg["num_attention_heads"]).items():
            m, n = Y.shape
            shape, key = f"{m}x{n}", f"{t}/{i}"
            c, s = step0_stats(Y, th[shape])
            cells[key] = dict(type=t, layer=i, shape=shape, **c)
            svs[key] = s
            mhash[key] = hashlib.sha256(np.ascontiguousarray(Y).tobytes()).hexdigest()
            if shape not in pos:
                pos[shape] = sketch_positions(m, n)
            sketches[shape][key] = Y[pos[shape]]
            keep[key] = sketches[shape][key]
            if m == n:
                sketches[shape][key + "^T"] = Y.T[pos[shape]]
            log(f"step0 {t:<18} layer {i:2d} {shape:>11} | KS {c['ks']:.5f} ({'ok' if c['ks_pass'] else 'FAIL >= 0.02'})"
                f" | >TW99 {c['n_above_tw99']:3d} | KS/(a) {c['ks_over_a']:.2f}")
    return cells, svs, mhash, dict(sketches), keep, pos, ck.loads


def a93_verdict(cells, model):
    limit = OUTLIER_LIMIT[model]
    ks_fail = sorted(k for k, c in cells.items() if not c["ks_pass"])
    with_outlier = sorted(k for k, c in cells.items() if c["n_above_tw99"] >= 1)
    ok = not ks_fail and len(with_outlier) <= limit
    by_type = {t: {s: dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)))
                   for s in ("ks", "ks_over_a", "n_above_tw99")
                   for v in [[c[s] for c in cells.values() if c["type"] == t]]}
                for t in TYPES if any(c["type"] == t for c in cells.values())}
    return dict(gate_ks=GATE_KS, outlier_limit=limit, n_matrices=len(cells),
                max_ks=max(c["ks"] for c in cells.values()), matrices_ks_not_below_gate=ks_fail,
                n_matrices_with_outlier=len(with_outlier), matrices_with_outlier=with_outlier,
                by_type=by_type, verdict="PASS" if ok else "FAIL",
                rule=("A9.3: every matrix has KS < 0.02 and at most "
                      f"{limit} of {len(cells)} matrices have a value above TW99"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(OUTLIER_LIMIT))
    outputs.add_out_dir(p)
    args = p.parse_args()
    model = args.model
    out = outputs.out_dir(args.out_dir)
    outputs.refuse_existing(out, out_names(model))
    require_format_check()
    repo, commit, sizes = pinned(model)
    print(f"{repo}@{REV}, pinned commit {commit}; output folder {out}; threads {thread_settings()}; "
          f"host {socket.gethostname()}", flush=True)

    from streaming import streamed  # imported here so the refusals above need no network
    t0 = time.time()
    with streamed(repo, commit, bin_files) as (folder, info):
        if info["sha"] != commit:
            raise RuntimeError(f"resolved commit {info['sha']} is not the pinned {commit}")
        got = {f: (folder / f).stat().st_size for f in info["files"]}
        if got != sizes:
            raise RuntimeError(f"files {got} differ from hf_meta.json {sizes}")
        cfg = json.loads((folder / "config.json").read_text())
        th = load_thresholds(list(shapes(cfg)))  # refuses if a shape's threshold is missing (A9.2)
        print(f"downloaded {info['bytes'] / 1e9:.2f} GB in {info['download_s']:.0f}s; {cfg['num_hidden_layers']}"
              f" layers, {cfg['num_attention_heads']} heads, shapes {list(th)}", flush=True)
        lfs = lfs_sha256(repo, commit, set(sizes))
        files = {}
        for f in sorted(sizes):
            h = file_sha256(folder / f)
            files[f] = dict(bytes=sizes[f], sha256=h, lfs_sha256=lfs.get(f),
                            matches_lfs=None if lfs.get(f) is None else h == lfs[f])
            print(f"{f}: sha256 {h} {'= LFS' if files[f]['matches_lfs'] else 'LFS ' + str(lfs.get(f))}", flush=True)
        bad = [f for f, v in files.items() if v["matches_lfs"] is False]
        if bad:
            raise RuntimeError(f"SHA-256 differs from the LFS sha256 for {bad}")
        tensors, embed = tensor_records(folder)
        print(f"hashed {len(tensors)} tensors; dtypes {sorted({v['dtype'] for v in tensors.values()})}", flush=True)
        cells, svs, mhash, sketches, keep, pos, loads = analyse(folder, cfg, th, log=lambda s: print(s, flush=True))
    if len(cells) != N_MATRICES[model]:
        raise RuntimeError(f"{len(cells)} matrices, expected {N_MATRICES[model]}")

    a93 = a93_verdict(cells, model)
    two_d = {n: v["sha256"] for n, v in tensors.items() if len(v["shape"]) == 2}
    other = {n: v["sha256"] for n, v in tensors.items() if len(v["shape"]) != 2}
    copies = scaled_copies(sketches)
    meta = dict(model=f"pythia-{model}", repo=repo, revision=REV, commit=commit, files=files,
                code_commit=os.environ.get("RMT_COMMIT"), host=socket.gethostname(), threads=thread_settings(),
                finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
                download_s=info["download_s"], shard_load_order=loads)
    check = dict(meta, amendment="A9.3", thresholds={s: th[s]["ks_q99"] for s in th}, **a93, matrices=cells)
    integ = dict(meta, amendment="A9.7 (v), step0", n_tensors=len(tensors),
                 dtypes=sorted({v["dtype"] for v in tensors.values()}),
                 identical_2d_tensors=groups(two_d), identical_other_tensors=groups(other),
                 identical_matrices=groups(mhash), sketch_positions="np.random.default_rng(0).integers(0, m, "
                 f"{SKETCH}), then .integers(0, n, {SKETCH}); one generator per shape",
                 **copies, matrix_sha256=mhash, tensors=tensors)
    names = out_names(model)
    if embed is not None:
        pos["x".join(map(str, embed.shape))] = sketch_positions(*embed.shape)
    (out / names[2]).write_text(json.dumps(dict(check, singular_values={k: v.tolist() for k, v in svs.items()})))
    np.savez_compressed(out / names[3], labels=np.array(list(keep) + ([EMBED] if embed is not None else [])),
                        **{f"m{j}": v.astype(np.float32) for j, v in enumerate(keep.values())},
                        **({f"m{len(keep)}": embed[pos["x".join(map(str, embed.shape))]].astype(np.float32)}
                           if embed is not None else {}),
                        **{f"pos_{s}_rows": r for s, (r, _) in pos.items()},
                        **{f"pos_{s}_cols": c for s, (_, c) in pos.items()})
    (out / names[1]).write_text(json.dumps(integ, indent=1))
    (out / names[0]).write_text(json.dumps(check, indent=1))

    print(f"\nsummary (A9.3 step-0 check and A9.7 (v) integrity, pythia-{model} step0)")
    print(f"  max KS {a93['max_ks']:.5f} (gate < {GATE_KS}); matrices not below it: "
          f"{len(a93['matrices_ks_not_below_gate'])} {a93['matrices_ks_not_below_gate']}")
    print(f"  matrices with a value above TW99: {a93['n_matrices_with_outlier']} of {a93['n_matrices']} "
          f"(limit {a93['outlier_limit']}) {a93['matrices_with_outlier']}")
    for t, v in a93["by_type"].items():
        print(f"  {t:<18} KS/(a) median {v['ks_over_a']['median']:.2f} [{v['ks_over_a']['min']:.2f}, "
              f"{v['ks_over_a']['max']:.2f}]")
    print(f"  identical 2-D tensors: {integ['identical_2d_tensors']}")
    print(f"  identical matrices after loading: {integ['identical_matrices']}")
    print(f"  identical 1-D/other tensors: {len(integ['identical_other_tensors'])} groups (biases, norms expected)")
    print(f"  scaled copies (|corr| > {COPY_CORR}): {len(copies['scaled_copies'])} "
          f"{[(c['a'], c['b'], round(c['scale'], 4)) for c in copies['scaled_copies']]}")
    print(f"  other pairs with |corr| > {NOISE_CORR}: {len(copies['partial_or_correlated'])}; "
          f"max |corr| of the rest {copies['max_abs_corr_other_pairs']:.4f}")
    print(f"VERDICT A9.3 {a93['verdict']}: {a93['rule']}")
    print(f"wrote {', '.join(str(out / n) for n in names)}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""Integrity check of PolyPythia checkpoints around a suspected mid-training restart (exploratory, descriptive).

Hugging Face discussion #2 on EleutherAI/pythia-410m-seed3 and -seed4 (opened
2026-10-25) claims both runs restarted from their own step-0 weights: seed3
between step75000 and step76000, seed4 between step122000 and step123000. This
checks that claim with our own code, and checks the files behind the A4.6 (ii)
statistics. For each checked revision:
  - the commit sha, against polypythia_full.json where that revision was used;
  - the SHA-256 of pytorch_model.bin, against the LFS sha256 Hugging Face lists;
  - the date of the branch's latest commit;
and per repository the number of distinct config.json files across all branches
and the open discussion titles. For a few matrices (every type at --layers, and
embed_in), between every pair of checked revisions and seed 0 (standard Pythia,
local cache) at step143000: the relative Frobenius distance ||A - B||_F / ||B||_F
and the cosine similarity of the flattened weights, plus each matrix's norm; and
the cosine between the step-0 weights of the checked seeds.

Streamed (scripts/streaming.py): each checkpoint is downloaded after a free-disk
check, hashed, its matrices extracted, and deleted. The extracted matrices (fp16,
as published) are kept in results/exploratory/integrity_extract/ (ignored by
git), so a rerun skips revisions already done. Analysis is unchanged by this.

Output: results/exploratory/integrity_polypythia.json (tracked).
"""
import argparse
import hashlib
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

from pythia import config, load_layer, open_rev
from polypythia_regime import FILES, TorchState
from streaming import streamed

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"
CHECKS = {  # (size, seed): revisions; for seeds 4 and 3 the claimed restart lies between the middle two
    ("410m", 4): ["step0", "step72000", "step122000", "step123000", "step143000"],
    ("410m", 3): ["step0", "step72000", "step75000", "step76000", "step143000"],
    # no restart claimed; checked because attention.dense layer 18 passes gate (a) at step72000
    ("410m", 6): ["step0", "step72000", "step143000"],
}
CROSS_SEED = [("410m", 4), ("410m", 3)]  # the two restarted runs whose initialisations are compared (A6.4)
LAYERS = [0, 12, 23]
REFERENCE = "seed0/step143000"
OUTPUT_PROJ = ("attention.dense", "mlp.dense_4h_to_h")  # small at init, so distances relative to step0 run large


def extract(f, layers, n_heads):
    mats = {f"{t}/{i}": Y.astype(np.float16) for i in layers for t, Y in load_layer(f, i, n_heads).items()}
    mats["embed_in"] = np.asarray(f.get_tensor("gpt_neox.embed_in.weight")).astype(np.float16)
    return mats


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(mats):
    """{matrix: {norm: {label: ||X||}, rel_frob: {"A|B": ||A - B|| / ||B||}, cosine: {"A|B": cos}}}."""
    out = {}
    for k in next(iter(mats.values())):
        X = {lab: m[k].astype(np.float64).ravel() for lab, m in mats.items()}
        nrm = {lab: float(np.linalg.norm(x)) for lab, x in X.items()}
        out[k] = dict(norm=nrm,
                      rel_frob={f"{a}|{b}": float(np.linalg.norm(X[a] - X[b]) / nrm[b]) for a, b in permutations(X, 2)},
                      cosine={f"{a}|{b}": float(X[a] @ X[b] / (nrm[a] * nrm[b])) for a, b in permutations(X, 2)})
    return out


def summarize(cmp):
    """Per ordered pair: median, min and max over matrices, separately for output projections and the rest."""
    out = {}
    for group, keep in (("other", lambda k: not k.startswith(OUTPUT_PROJ)), ("output_proj", lambda k: k.startswith(OUTPUT_PROJ))):
        ks = [k for k in cmp if keep(k)]
        for s in ("rel_frob", "cosine"):
            for pair in cmp[ks[0]][s]:
                v = [cmp[k][s][pair] for k in ks]
                out.setdefault(group, {}).setdefault(s, {})[pair] = dict(median=float(np.median(v)), min=float(min(v)),
                                                                         max=float(max(v)), n=len(v))
    return out


def repo_metadata(api, repo, revs):
    branches = {b.name: b.target_commit for b in api.list_repo_refs(repo).branches}
    configs, no_config = {}, []
    for name in branches:
        try:
            with streamed(repo, name, ["config.json"]) as (folder, _):
                configs.setdefault(json.dumps(json.loads((folder / "config.json").read_text()), sort_keys=True),
                                   []).append(name)
        except FileNotFoundError:  # a branch without config.json is recorded, not fatal
            no_config.append(name)
    return dict(n_branches=len(branches), n_distinct_configs=len(configs),
                config_branch_counts=sorted(len(v) for v in configs.values()),
                branches_without_config=sorted(no_config, key=lambda b: int(b.removeprefix("step"))
                                               if b.removeprefix("step").isdigit() else -1),
                last_commit={r: api.list_repo_commits(repo, revision=r)[0].created_at.isoformat() for r in revs},
                discussions=[dict(num=d.num, status=d.status, created=d.created_at.isoformat(), title=d.title,
                                  pull_request=d.is_pull_request) for d in api.get_repo_discussions(repo)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[k for _, k in CHECKS])
    p.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    out_path, cache = args.out_dir / "integrity_polypythia.json", args.out_dir / "integrity_extract"
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    full_path = args.out_dir / "polypythia_full.json"
    recorded = json.loads(full_path.read_text()) if full_path.exists() else {}
    api, t0 = HfApi(), time.time()
    # layers can differ between entries (seed 6 adds the layer whose gate (a) passed); each entry records its own
    report["settings"] = dict(report.get("settings", {}), reference="EleutherAI/pythia-<size>@step143000 (local cache)",
                              rel_frob="||A - B||_F / ||B||_F, key 'A|B'", output_proj=list(OUTPUT_PROJ))
    report["settings"].setdefault("layers", args.layers)
    for (size, seed), revs in CHECKS.items():
        if seed not in args.seeds:
            continue
        repo, key = f"EleutherAI/pythia-{size}-seed{seed}", f"{size}/seed{seed}"
        entry = report.setdefault(key, dict(repo=repo, files={}))
        entry["layers"] = args.layers
        (cache / f"{size}-seed{seed}").mkdir(parents=True, exist_ok=True)
        for rev in revs:
            npz = cache / f"{size}-seed{seed}" / f"{rev}.npz"
            if rev in entry["files"] and npz.exists():
                print(f"{repo}@{rev}: done, skipped", flush=True)
                continue
            lfs = {s.rfilename: s.lfs.sha256 for s in api.model_info(repo, revision=rev, files_metadata=True).siblings
                   if s.lfs}["pytorch_model.bin"]
            with streamed(repo, rev, FILES) as (folder, info):
                cfg = json.loads((folder / "config.json").read_text())
                got = sha256(folder / "pytorch_model.bin")
                np.savez(npz, **extract(TorchState(folder / "pytorch_model.bin"), args.layers, cfg["num_attention_heads"]))
            rec = recorded.get(f"{key}/{rev}", {}).get("sha")
            entry["files"][rev] = dict(commit=info["sha"], recorded_commit=rec,
                                       commit_matches_record=None if rec is None else rec == info["sha"],
                                       sha256=got, lfs_sha256=lfs, sha256_matches_lfs=got == lfs, bytes=info["bytes"])
            out_path.write_text(json.dumps(report, indent=1))
            print(f"{repo}@{rev}: sha256 {'matches' if got == lfs else 'DOES NOT MATCH'} LFS, commit "
                  f"{info['sha'][:10]} (recorded {rec[:10] if rec else '-'}), {info['download_s']:.0f}s", flush=True)
        mats = {rev: dict(np.load(cache / f"{size}-seed{seed}" / f"{rev}.npz")) for rev in revs}
        with open_rev(size, "step143000") as f0:
            mats[REFERENCE] = extract(f0, args.layers, config(size)["num_attention_heads"])
        entry["metadata"] = repo_metadata(api, repo, revs)
        entry["matrices"] = compare(mats)
        entry["summary"] = summarize(entry["matrices"])
        out_path.write_text(json.dumps(report, indent=1))
        s = entry["summary"]["other"]
        print(f"{repo}: rel_frob vs step0, median over non-output-projection matrices: "
              + ", ".join(f"{r} {s['rel_frob'][f'{r}|step0']['median']:.3f}" for r in revs[1:]), flush=True)
        print(f"{repo}: cosine vs step0, median over non-output-projection matrices: "
              + ", ".join(f"{r} {s['cosine'][f'{r}|step0']['median']:.3f}" for r in revs[1:]), flush=True)
        if len(revs) >= 4:
            a, b = revs[2], revs[3]
            print(f"{repo}: cosine {a}|{b} median {s['cosine'][f'{a}|{b}']['median']:.3f}", flush=True)
    steps0 = {f"seed{k}": cache / f"{size}-seed{k}" / "step0.npz" for (size, k) in CROSS_SEED}
    if all(path.exists() for path in steps0.values()):  # are the restarted runs' initialisations distinct?
        c = compare({lab: dict(np.load(path)) for lab, path in steps0.items()})
        pair = "|".join(steps0)
        v = {k: m["cosine"][pair] for k, m in c.items()}
        report["cross_seed_step0_cosine"] = dict(pair=pair, n=len(v), min=min(v.values()), max=max(v.values()), per_matrix=v)
        out_path.write_text(json.dumps(report, indent=1))
        print(f"step0 cosine {pair}: [{min(v.values()):.4f}, {max(v.values()):.4f}] over {len(v)} matrices", flush=True)
    print(f"\nintegrity: {time.time() - t0:.0f}s, {out_path}")


if __name__ == "__main__":
    main()

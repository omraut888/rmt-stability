"""A9.10.2 provenance test for shared files: cosine similarity only.

For one needed checkpoint (default Pythia-12B step143000, the only H6/H7
checkpoint of a counted model that needs it), every weight file whose LFS hash
is shared with other branches (results/extension/lfs_hash_audit.json, `main`
excluded) is assigned to one branch, or the checkpoint is invalid.

Procedure, fixed in A9.10.2 before any file in the test is read:
  - carriers: the branches carrying the shared file (same LFS sha256);
  - neighbours of a carrier at step s: on each side, the branch s - 1000 / s + 1000
    if published, otherwise the nearest published branch on that side (none past the
    last branch). A neighbour is eligible only if all its own pytorch_model*.bin files
    have hashes unique across all branches; an ineligible neighbour is not replaced;
  - matrices: the A9.9 restart set (Q, K, V split per head from query_key_value, and
    mlp.dense_h_to_4h) of the tensors stored in the shared file itself, each oriented
    m <= n in float64, sketched at the A9.9 positions (step0_extension.sketch_positions)
    and compared with the same (type, layer) at the neighbour;
  - per carrier and eligible neighbour: the median sketch cosine over those matrices;
    d = 1 - (the largest median over the carrier's eligible neighbours);
  - the file is genuine at the carrier with the smallest d if (i) its largest median
    cosine exceeds 0.99 and (ii) its d is at most one fifth of every other carrier's d.
    It is stale at every other carrier. If either condition fails, the checkpoint is
    invalid. A carrier with no eligible neighbour has no d, so (ii) cannot be checked,
    and the checkpoint is invalid. A tie for the smallest d fails (ii);
  - the checkpoint is valid only if every shared file is assigned to it.
Only cosine similarity is computed: no spectral, gate or regime statistic.

Files. A shared file is the same file at every carrier, so it is downloaded once
(from the target branch). Every download is at the commit recorded in the audit, and
every file's SHA-256 is compared with the audit's LFS sha256 before it is read.
Downloads go one shard at a time through scripts/streaming.py and are deleted after
sketching, so the disk holds one shard at a time; only the sketches are kept.

Output in --out-dir (scripts/outputs.py; $RMT_ROOT/outputs on the cluster):
  provenance_<model>_<revision>.json   every carrier's per-neighbour medians, per-matrix
                                        cosines, d, the assignment and the verdict (committed)
An existing output, in the folder or committed, makes the script refuse.
"""
import argparse
import hashlib
import json
import os
import re
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import outputs
from pythia import BIN_INDEX, BIN_SINGLE
from restart_rule import RESTART_TYPES, sketch_cosine
from rmt.mp import orient
from step0_extension import sketch_positions

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "extension" / "lfs_hash_audit.json"
STEP_GAP = 1000
MIN_COSINE = 0.99   # condition (i)
RATIO = 5.0         # condition (ii): d_genuine <= d_other / RATIO
_BIN = re.compile(r"pytorch_model(-\d{5}-of-\d{5})?\.bin")
_RESTART_TENSOR = re.compile(r"gpt_neox\.layers\.(\d+)\.(attention\.query_key_value|mlp\.dense_h_to_4h)\.weight")


def out_name(model, rev):
    return f"provenance_{model}_{rev}.json"


def step_of(branch):
    return int(branch.removeprefix("step"))


def published(branches):
    """Step branches, ascending; `main` is excluded (A9.10.1)."""
    return sorted((b for b in branches if b.startswith("step")), key=step_of)


def bin_names(files):
    return sorted(f for f in files if _BIN.fullmatch(f))


def occurrences(branches):
    """{sha256: set of step branches carrying a file with it}."""
    occ = {}
    for br in published(branches):
        for m in branches[br]["files"].values():
            occ.setdefault(m["sha256"], set()).add(br)
    return occ


def unique(branches, occ, br):
    """True if every .bin file of the branch has a hash found at no other step branch."""
    names = bin_names(branches[br]["files"])
    return bool(names) and all(occ[branches[br]["files"][f]["sha256"]] == {br} for f in names)


def neighbours(branches, occ, br):
    """[{branch, side, eligible}] for the A9.10.2 neighbours of br (at most one per side)."""
    steps = published(branches)
    s, out = step_of(br), []
    for side, sign in (("below", -1), ("above", 1)):
        exact = f"step{s + sign * STEP_GAP}"
        if exact in branches:
            nb = exact
        else:
            side_steps = [b for b in steps if (step_of(b) - s) * sign > 0]
            nb = (max if sign < 0 else min)(side_steps, key=step_of) if side_steps else None
        if nb is not None:
            out.append(dict(branch=nb, side=side, eligible=unique(branches, occ, nb)))
    return out


def shared_files(branches, occ, rev):
    """{file: sorted carriers} for the .bin files at rev whose hash is shared with another branch."""
    files = branches[rev]["files"]
    return {f: sorted(occ[files[f]["sha256"]], key=step_of) for f in bin_names(files)
            if len(occ[files[f]["sha256"]]) > 1}


def restart_mats(name, W, n_heads):
    """{"<type>/<layer>": oriented float64 matrix} for one stored tensor of the A9.9 restart set.

    Q, K, V are split as pythia.load_layer splits query_key_value."""
    m = _RESTART_TENSOR.fullmatch(name)
    if not m:
        return {}
    i, kind = int(m.group(1)), m.group(2)
    W = np.asarray(W, np.float64)
    if kind == "mlp.dense_h_to_4h":
        return {f"mlp.dense_h_to_4h/{i}": orient(W)[0]}
    hidden = W.shape[1]
    per_head = W.reshape(n_heads, 3, hidden // n_heads, hidden)
    return {f"{t}/{i}": orient(per_head[:, j].reshape(hidden, hidden))[0] for j, t in enumerate("QKV")}


def assert_restart_types():
    assert set(RESTART_TYPES) == {"Q", "K", "V", "mlp.dense_h_to_4h"}, RESTART_TYPES


def sketch_tensors(state, names, n_heads):
    """{key: float64 sketch} of the restart matrices in `names` of a loaded state dict."""
    out, pos = {}, {}
    for name in names:
        for key, Y in restart_mats(name, state[name].float().numpy(), n_heads).items():
            shape = Y.shape
            if shape not in pos:
                pos[shape] = sketch_positions(*shape)
            out[key] = Y[pos[shape]]
    return out


def median_cosines(file_sketch, nb_sketch):
    """(median, {key: cosine}) over the file's restart matrices; every key must exist at the neighbour."""
    missing = sorted(set(file_sketch) - set(nb_sketch))
    if missing:
        raise KeyError(f"neighbour lacks {missing}")
    cos = {k: sketch_cosine(file_sketch[k], nb_sketch[k]) for k in sorted(file_sketch)}
    return float(np.median(list(cos.values()))), cos


def assign(carrier_best):
    """A9.10.2 assignment from {carrier: largest median cosine over eligible neighbours, or None}.

    Returns {genuine (branch or None), d, condition_i, condition_ii, reason}."""
    d = {c: (None if b is None else 1.0 - b) for c, b in carrier_best.items()}
    res = dict(d=d, genuine=None, condition_i=None, condition_ii=None, min_cosine=MIN_COSINE, ratio=RATIO)
    no_d = sorted(c for c, v in d.items() if v is None)
    if no_d:
        return dict(res, reason=f"carriers with no eligible neighbour, so no d: {no_d}")
    order = sorted(d, key=lambda c: d[c])
    win = order[0]
    res["candidate"] = win
    res["condition_i"] = bool(carrier_best[win] > MIN_COSINE)
    others = [d[c] for c in order[1:]]
    res["condition_ii"] = bool(all(d[win] <= v / RATIO for v in others) and all(v != d[win] for v in others))
    if res["condition_i"] and res["condition_ii"]:
        return dict(res, genuine=win, reason="conditions (i) and (ii) hold")
    failed = [n for n, ok in (("(i)", res["condition_i"]), ("(ii)", res["condition_ii"])) if not ok]
    return dict(res, reason=f"condition {' and '.join(failed)} fails at {win}")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo, commit, names, expected, log):
    """Context manager over streaming.streamed that checks the commit and each file's sha256 first."""
    from contextlib import contextmanager

    import streaming

    @contextmanager
    def run():
        with streaming.streamed(repo, commit, set(names)) as (folder, info):
            if info["sha"] != commit:
                raise RuntimeError(f"resolved commit {info['sha']} is not the audited {commit}")
            for f in names:
                if f in expected:
                    h = file_sha256(folder / f)
                    if h != expected[f]:
                        raise RuntimeError(f"{repo}@{commit[:10]}/{f}: sha256 {h} is not the audited {expected[f]}")
                    log(f"  {f}: sha256 {h[:16]}… = audit; {info['download_s']:.0f}s")
            yield folder
    return run()


def num_heads(repo, commit):
    """num_attention_heads from config.json at the audited commit (a small non-LFS file)."""
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(repo, "config.json", revision=commit)).read_text())["num_attention_heads"]


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def branch_sketches(repo, br, needed, n_heads, log):
    """Sketches of the restart matrices from the stored tensors `needed`, one shard of br at a time."""
    files = br["files"]
    expected = {f: m["sha256"] for f, m in files.items()}
    shard_names = bin_names(files)
    if len(shard_names) == 1 and shard_names[0] == BIN_SINGLE:
        where = {n: BIN_SINGLE for n in needed}
    else:
        with fetch(repo, br["commit"], [BIN_INDEX], expected, log) as folder:
            wm = json.loads((folder / BIN_INDEX).read_text())["weight_map"]
        missing = sorted(set(needed) - set(wm))
        if missing:
            raise KeyError(f"{repo}@{br['commit'][:10]}: index lacks {missing}")
        where = {n: wm[n] for n in needed}
    out, order = {}, []
    for shard in sorted(set(where.values())):
        names = sorted(n for n in needed if where[n] == shard)
        with fetch(repo, br["commit"], [shard], expected, log) as folder:
            state = load(folder / shard)
            absent = sorted(set(names) - set(state))
            if absent:
                raise KeyError(f"{shard} lacks {absent} although the index lists them there")
            out.update(sketch_tensors(state, names, n_heads))
            del state
        order.append(shard)
    return out, order


def run(model, rev, audit, log=print):
    assert_restart_types()
    repo = f"EleutherAI/pythia-{model}"
    branches = audit["branches"][repo]
    occ = occurrences(branches)
    shared = shared_files(branches, occ, rev)
    if not shared:
        raise SystemExit(f"{repo}@{rev}: no shared file; the provenance test does not apply (A9.10.2)")
    if any(f == BIN_SINGLE for f in shared) and len(bin_names(branches[rev]["files"])) > 1:
        raise RuntimeError("unexpected mix of single and sharded .bin files")
    log(f"{repo}@{rev}: shared files {shared}")

    target = branches[rev]
    n_heads = num_heads(repo, target["commit"])

    # 1. each shared file once, from the target branch: the restart tensors it actually stores
    expected = {f: m["sha256"] for f, m in target["files"].items()}
    file_sketch, file_tensors = {}, {}
    for f in shared:
        log(f"shared file {f}: downloading once")
        with fetch(repo, target["commit"], [f], expected, log) as folder:
            state = load(folder / f)
            names = sorted(n for n in state if _RESTART_TENSOR.fullmatch(n))
            file_tensors[f] = names
            file_sketch[f] = sketch_tensors(state, names, n_heads)
            del state
        log(f"  {len(file_sketch[f])} restart matrices from {len(names)} stored tensors")

    # 2. neighbours of every carrier, fixed before any neighbour is read
    plan = {f: {c: neighbours(branches, occ, c) for c in carriers} for f, carriers in shared.items()}
    to_read = sorted({nb["branch"] for p in plan.values() for nbs in p.values() for nb in nbs if nb["eligible"]},
                     key=step_of)
    needed = sorted({n for names in file_tensors.values() for n in names})
    log(f"eligible neighbours to read: {to_read}")
    nb_sketch, nb_loads = {}, {}
    for b in to_read:
        log(f"neighbour {b}")
        nb_sketch[b], nb_loads[b] = branch_sketches(repo, branches[b], needed, n_heads, log)

    # 3. cosines, d and assignment, per shared file
    results = {}
    for f, carriers in shared.items():
        cands = {}
        for c in carriers:
            rows = []
            for nb in plan[f][c]:
                row = dict(nb)
                if nb["eligible"]:
                    med, cos = median_cosines(file_sketch[f], nb_sketch[nb["branch"]])
                    row.update(median_cosine=med, n_matrices=len(cos), min_cosine=min(cos.values()),
                               max_cosine=max(cos.values()), cosines=cos)
                rows.append(row)
            meds = [r["median_cosine"] for r in rows if "median_cosine" in r]
            cands[c] = dict(neighbours=rows, best_median_cosine=max(meds) if meds else None)
        a = assign({c: v["best_median_cosine"] for c, v in cands.items()})
        for c in cands:
            cands[c]["d"] = a["d"][c]
        results[f] = dict(sha256=target["files"][f]["sha256"], carriers=carriers, restart_tensors=file_tensors[f],
                          n_matrices=len(file_sketch[f]), candidates=cands, assignment=a,
                          assigned_to_target=a["genuine"] == rev)
        log(f"\n{f} (sha256 {results[f]['sha256'][:16]}…, {len(file_sketch[f])} matrices)")
        for c, v in cands.items():
            for r in v["neighbours"]:
                tail = (f"median cosine {r['median_cosine']:.6f} [{r['min_cosine']:.6f}, {r['max_cosine']:.6f}]"
                        if "median_cosine" in r else "not eligible (shares a file hash)")
                log(f"  carrier {c:>10} neighbour {r['branch']:>10} ({r['side']}): {tail}")
            log(f"  carrier {c:>10} d = {v['d'] if v['d'] is None else format(v['d'], '.6g')}")
        log(f"  -> genuine at {a['genuine']}; {a['reason']}")

    valid = all(r["assigned_to_target"] for r in results.values())
    return dict(amendment="A9.10.2 provenance test", repo=repo, revision=rev, commit=target["commit"],
                rule=dict(step_gap=STEP_GAP, min_cosine=MIN_COSINE, ratio=RATIO, matrix_types=list(RESTART_TYPES),
                          sketch="step0_extension.sketch_positions (A9.9)"),
                files=results, neighbour_shard_load_order=nb_loads,
                verdict="VALID" if valid else "INVALID",
                reason=("every shared file is assigned to the target branch" if valid else
                        "a shared file is not assigned to the target branch (A9.10.2)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="12b")
    p.add_argument("--revision", default="step143000")
    outputs.add_out_dir(p)
    args = p.parse_args()
    out = outputs.out_dir(args.out_dir)
    name = out_name(args.model, args.revision)
    outputs.refuse_existing(out, [name])
    audit = json.loads(AUDIT.read_text())
    t0 = time.time()
    print(f"provenance test {args.model} {args.revision}; output {out / name}; host {socket.gethostname()}", flush=True)
    rec = run(args.model, args.revision, audit, log=lambda s: print(s, flush=True))
    rec.update(code_commit=os.environ.get("RMT_COMMIT"), host=socket.gethostname(),
               finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1))
    (out / name).write_text(json.dumps(rec, indent=1))
    print(f"\nVERDICT {rec['verdict']}: {rec['reason']}")
    print(f"wrote {out / name}; total {time.time() - t0:.0f}s")
    return 0 if rec["verdict"] == "VALID" else 2


if __name__ == "__main__":
    raise SystemExit(main())

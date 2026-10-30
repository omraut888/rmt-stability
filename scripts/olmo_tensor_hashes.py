"""OLMo tensor identity: are repeated step-0 statistics a loader bug or repeated weights? (exploratory)

In summary_olmo.json several step0-tokens0B matrices have bit-identical bulk KS,
bulk IPR and excess kurtosis (q, k, v of layer 0 equal those of layer 14; q
layer 4 equals o layer 7; q layer 15 equals o layer 1). Those statistics do not
change under transposition or a sign flip, so equal statistics can come from
equal matrices up to those operations, or from the loader returning one tensor
for two names.

For each A4.6 (iii) revision of allenai/OLMo-1B-0724-hf this records:
  - per tensor in the shards: dtype, shape and the SHA-256 of its raw bytes as
    stored, plus, for 2-D tensors, the SHA-256 of -W, of W^T and of -W^T;
  - groups of tensor names whose raw bytes are identical;
  - pairs of projection weights equal up to transposition or sign
    (W_a == +/-W_b or +/-W_b^T), from those hashes;
  - the loader check: olmo_regime.matrices, unmodified, is run on the
    checkpoint; for every (type, layer) it yields, the tensor name it requested
    (against the expected model.layers.<i>.<proj>.weight) and the SHA-256 of the
    yielded float64 matrix (against an independent float64 conversion of the
    array served for that name). If the loader mapped two layers to one tensor,
    a wrong or repeated name would show, or the yielded groups would differ from
    the raw-tensor groups.
  - with --statistic-matches: for every pair of matrices whose step-0 statistics
    coincide in summary_olmo.json (bulk KS alone, or bulk KS, bulk IPR and
    excess kurtosis together), whether their entries are the same multiset
    (SHA-256 of the sorted entries): the statistics are invariant under row and
    column permutations, which the raw, sign and transpose hashes do not cover.
  - with --scaled-copies: for every pair of same-shape projection weights (and
    each square weight against the transpose of the others; down_proj^T against
    gate and up), the correlation of their entries on a fixed random sketch of
    SKETCH positions, and for |corr| > COPY_CORR the fitted scale c (W_a = c W_b)
    and the largest residual |W_a - c W_b| / max|W_a| on the sketch; for other
    pairs above NOISE_CORR (partial copies), the median ratio c and the share of
    sketch positions where W_a == c W_b to 1e-6 of max|W_a|. Exact hashes miss
    scaled copies whose factor is not a power of two.
No statistic is computed and nothing in summary_olmo.json is changed.

Tensors are read with HTTP range requests straight into memory (safetensors
stores a JSON header of byte offsets), so the 4.7 GB shard is never written to
disk; only config.json and the shard index are downloaded (scripts/streaming.py).
The files read are those of the revision's commit sha, which is recorded.

Output: results/exploratory/olmo_tensor_hashes.json (tracked).
"""
import argparse
import hashlib
import json
import struct
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

import olmo_regime
from olmo_regime import NAMES, REPO, REVISIONS, TYPES
from rmt.mp import orient
from streaming import streamed

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"
PROJ = tuple(NAMES.values())
DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
CHUNK = 1 << 24


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def get_range(url, start, end, retries=4):
    """Bytes [start, end] (inclusive) of url."""
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"{url}: HTTP {r.status} to a range request")
                buf = bytearray()
                while chunk := r.read(CHUNK):
                    buf += chunk
            if len(buf) != end - start + 1:
                raise IOError(f"{url}: got {len(buf)} bytes, expected {end - start + 1}")
            return bytes(buf)
        except (IOError, OSError) as e:
            if k == retries - 1:
                raise
            print(f"  retry {k + 1} after {e}", flush=True)
            time.sleep(5 * (k + 1))


class RemoteShard:
    """safe_open-like reader of one safetensors shard over HTTP range requests; logs what is served."""

    def __init__(self, url):
        self.url = url
        n = struct.unpack("<Q", get_range(url, 0, 7))[0]
        self.header = {k: v for k, v in json.loads(get_range(url, 8, 8 + n - 1)).items() if k != "__metadata__"}
        self.base = 8 + n
        self.served = defaultdict(int)
        self.raw = {}

    def keys(self):
        return list(self.header)

    def get_tensor(self, name):
        h = self.header[name]
        lo, hi = h["data_offsets"]
        W = np.frombuffer(get_range(self.url, self.base + lo, self.base + hi - 1),
                          dtype=DTYPES[h["dtype"]]).reshape(h["shape"])
        self.served[name] += 1
        self.raw[name] = record(W, h["dtype"])
        return W


def record(W, dtype):
    rec = dict(dtype=dtype, shape=list(W.shape), raw=sha(W))
    if W.ndim == 2:
        rec.update(neg=sha(-W), T=sha(W.T), negT=sha(-W.T))
    return rec


def groups(by_key):
    """[[keys with equal hash], ...] for hashes shared by more than one key."""
    inv = defaultdict(list)
    for k, h in by_key.items():
        inv[h].append(k)
    return sorted(sorted(v) for v in inv.values() if len(v) > 1)


def related_pairs(hashes):
    """Projection-weight pairs equal up to transposition or sign, with the relation."""
    names = sorted(n for n in hashes if n.endswith(tuple(p + ".weight" for p in PROJ)))
    by_raw = defaultdict(list)
    for n in names:
        by_raw[hashes[n]["raw"]].append(n)
    label = {"raw": "a == b", "neg": "a == -b", "T": "a == b^T", "negT": "a == -b^T"}
    # each relation is symmetric in a and b, so a < b lists every pair once
    return [dict(a=a, b=b, relation=label[rel]) for b in names for rel in label
            for a in by_raw.get(hashes[b][rel], []) if a < b]


def raw_groups_as_loader_keys(raw_groups):
    """Raw-tensor groups of projection weights, renamed to the loader's type/layer keys."""
    back = {f"model.layers.{i}.{NAMES[t]}.weight": f"{t}/{i}" for t in TYPES for i in range(64)}
    return sorted(sorted(back[n] for n in g) for g in raw_groups if all(n in back for n in g))


def check_revision(rev):
    with streamed(REPO, rev, ["config.json", "model.safetensors.index.json"]) as (folder, info):
        weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {s: RemoteShard(f"https://huggingface.co/{REPO}/resolve/{info['sha']}/{s}")
                  for s in sorted(set(weight_map.values()))}
        requested, last = {}, {}

        class Tracking:  # records the name and array olmo_regime.matrices asks for
            def __init__(self, shard):
                self.shard = shard

            def get_tensor(self, name):
                last["name"], last["array"] = name, self.shard.get_tensor(name)
                return last["array"]

        opened = olmo_regime.safe_open
        olmo_regime.safe_open = lambda path, fw: Tracking(shards[Path(path).name])
        yielded, direct = {}, {}
        try:
            for t, i, Y in olmo_regime.matrices(folder):
                key = f"{t}/{i}"
                requested[key] = last["name"]
                yielded[key] = sha(Y)
                # our own conversion of the array served for that name, as the loader documents it
                direct[key] = sha(orient(last["array"].astype("float64"))[0])
                print(f"  {rev} {key:<8} <- {last['name']}", flush=True)
        finally:
            olmo_regime.safe_open = opened
        for s, shard in shards.items():  # the rest (embeddings, norms) for the raw-identity check
            for name in shard.keys():
                if name not in shard.raw:
                    shard.get_tensor(name)
        hashes = {n: dict(shard=s, **shard.raw[n]) for s, shard in shards.items() for n in shard.raw}
        served_twice = sorted(n for shard in shards.values() for n, c in shard.served.items() if c > 1)
        return info, weight_map, hashes, requested, yielded, direct, served_twice


def statistic_matches(rev):
    """Groups of (type, layer) whose statistics coincide in summary_olmo.json, by which statistics."""
    summ = json.loads((OUT_DIR / "summary_olmo.json").read_text())["summary"]
    stats = {f"{t}/{i}": tuple(summ[t][rev][s]["per_layer"][i] for s in ("bulk_ks", "bulk_ipr", "excess_kurtosis"))
             for t in summ for i in range(len(summ[t][rev]["bulk_ks"]["per_layer"]))}
    return dict(all_three=groups({k: repr(v) for k, v in stats.items()}),
                bulk_ks=groups({k: repr(v[0]) for k, v in stats.items()}))


def multiset_check(rev, sha_commit, keys):
    """{type/layer: SHA-256 of the sorted entries} for the named matrices, read over HTTP ranges."""
    with streamed(REPO, rev, ["model.safetensors.index.json"]) as (folder, _):
        weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    shards, out = {}, {}
    for k in sorted(keys):
        t, i = k.split("/")
        name = f"model.layers.{i}.{NAMES[t]}.weight"
        s = weight_map[name]
        if s not in shards:
            shards[s] = RemoteShard(f"https://huggingface.co/{REPO}/resolve/{sha_commit}/{s}")
        W = shards[s].get_tensor(name)
        out[k] = dict(sorted_entries=sha(np.sort(W, axis=None)), raw=sha(W))
    return out


SKETCH = 200_000
COPY_CORR = 0.99
NOISE_CORR = 0.02  # about 9 standard errors of a correlation on SKETCH independent entries


def scaled_copies(rev, sha_commit):
    """Same-shape projection pairs whose entries are (near) scaled copies, from a fixed random sketch."""
    with streamed(REPO, rev, ["model.safetensors.index.json"]) as (folder, _):
        weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    shards, sketches = {}, defaultdict(dict)  # {(shape as stored): {label: sketch}}
    rng = np.random.default_rng(0)
    pos = {}
    names = sorted(n for n in weight_map if n.endswith(tuple(p + ".weight" for p in PROJ)))
    for name in names:
        s = weight_map[name]
        if s not in shards:
            shards[s] = RemoteShard(f"https://huggingface.co/{REPO}/resolve/{sha_commit}/{s}")
        W = shards[s].get_tensor(name).astype(np.float64)
        i, proj = name.split(".")[2], name.split(".")[4].removesuffix("_proj")
        for lab, X in ((f"{proj}/{i}", W), (f"{proj}/{i}^T", W.T)):
            if not lab.endswith("^T") or W.shape[0] == W.shape[1] or proj == "down":
                key = X.shape
                if key not in pos:
                    pos[key] = (rng.integers(0, key[0], SKETCH), rng.integers(0, key[1], SKETCH))
                sketches[key][lab] = X[pos[key]]
    pairs, others, max_other = [], [], 0.0
    for key, sk in sketches.items():
        labs = sorted(sk)
        Z = np.stack([sk[l] for l in labs])
        Zc = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
        C = Zc @ Zc.T / Z.shape[1]
        for a in range(len(labs)):
            for b in range(a + 1, len(labs)):
                la, lb = labs[a], labs[b]
                if la.split("^")[0] == lb.split("^")[0] or (la.endswith("^T") and lb.endswith("^T")):
                    continue  # a matrix with its own transpose; or both transposed (same as neither)
                r = float(C[a, b])
                if abs(r) > COPY_CORR:
                    c = float(sk[la] @ sk[lb] / (sk[lb] @ sk[lb]))
                    resid = float(np.abs(sk[la] - c * sk[lb]).max() / np.abs(sk[la]).max())
                    pairs.append(dict(a=la, b=lb, shape=list(key), corr=r, scale=c, max_rel_residual=resid))
                else:
                    max_other = max(max_other, abs(r))
                    rec = dict(a=la, b=lb, shape=list(key), corr=r)
                    if abs(r) > NOISE_CORR:  # partial copy: share of positions where a == c b exactly
                        ratio = sk[la] / np.where(sk[lb] == 0, np.nan, sk[lb])
                        c = float(np.nanmedian(ratio))
                        rec.update(scale=c, shared_fraction=float(np.mean(
                            np.abs(sk[la] - c * sk[lb]) <= 1e-6 * np.abs(sk[la]).max())))
                    others.append(rec)
    return dict(sketch=SKETCH, threshold=COPY_CORR, pairs=sorted(pairs, key=lambda p: (p["b"], p["a"])),
                max_abs_corr_other_pairs=max_other,
                n_other_pairs_above_noise=sum(abs(p["corr"]) > NOISE_CORR for p in others), noise_corr=NOISE_CORR,
                other_pairs_above_noise=sorted((p for p in others if abs(p["corr"]) > NOISE_CORR),
                                               key=lambda p: -abs(p["corr"])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--revisions", nargs="+", default=REVISIONS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--statistic-matches", action="store_true",
                   help="also check, for matrices with coinciding statistics, whether their entries are one multiset")
    p.add_argument("--scaled-copies", action="store_true",
                   help="also scan same-shape projection weights for scaled copies (sketch correlation)")
    args = p.parse_args()
    out = args.out_dir / "olmo_tensor_hashes.json"
    report = json.loads(out.read_text()) if out.exists() else dict(repo=REPO, revisions={})
    for rev in args.revisions:
        if rev in report["revisions"]:
            print(f"{rev}: done before, skipped", flush=True)
            continue
        t0 = time.time()
        info, weight_map, hashes, requested, yielded, direct, served_twice = check_revision(rev)
        expected = {k: f"model.layers.{k.split('/')[1]}.{NAMES[k.split('/')[0]]}.weight" for k in requested}
        raw = groups({n: h["raw"] for n, h in hashes.items()})
        loader = dict(n=len(yielded),
                      wrong_name=sorted(k for k in requested if requested[k] != expected[k]),
                      names_requested_more_than_once=sorted(n for n in set(requested.values())
                                                           if list(requested.values()).count(n) > 1),
                      yield_differs_from_expected_tensor=sorted(k for k in yielded if yielded[k] != direct[k]),
                      identical_groups=groups(yielded),
                      tensors_fetched_more_than_once=served_twice)
        rec = dict(commit=info["sha"], n_tensors=len(hashes), missing_from_index=sorted(set(weight_map) - set(hashes)),
                   tensors=hashes, identical_raw_groups=raw, related_projection_pairs=related_pairs(hashes),
                   loader=loader, loader_groups_equal_raw_groups=loader["identical_groups"] == raw_groups_as_loader_keys(raw),
                   seconds=round(time.time() - t0, 1))
        report["revisions"][rev] = rec
        out.write_text(json.dumps(report, indent=1))
        bad = loader["wrong_name"] or loader["names_requested_more_than_once"] or loader["yield_differs_from_expected_tensor"]
        print(f"{rev}: {len(hashes)} tensors, {len(raw)} groups of identical raw tensors, "
              f"{len(rec['related_projection_pairs'])} projection pairs equal up to sign/transpose; loader "
              f"{'PROBLEM ' + json.dumps({k: v for k, v in loader.items() if k not in ('n', 'identical_groups')}) if bad else 'maps every (type, layer) to its own tensor'}; "
              f"loader groups {'equal' if rec['loader_groups_equal_raw_groups'] else 'DIFFER'} from raw ({rec['seconds']:.0f}s)",
              flush=True)
        for g in raw:
            print(f"  identical raw: {g}", flush=True)
        for pr in rec["related_projection_pairs"]:
            print(f"  related: {pr['relation']}: a={pr['a']} b={pr['b']}", flush=True)
    if args.statistic_matches:
        for rev in args.revisions:
            rec = report["revisions"][rev]
            matches = statistic_matches(rev)
            keys = {k for kind in matches.values() for g in kind for k in g}
            h = multiset_check(rev, rec["commit"], keys) if keys else {}
            rec["statistic_matches"] = {
                kind: [dict(matrices=g, same_raw=len({h[k]["raw"] for k in g}) == 1,
                            same_multiset=len({h[k]["sorted_entries"] for k in g}) == 1) for g in gs]
                for kind, gs in matches.items()}
            out.write_text(json.dumps(report, indent=1))
            for kind, gs in rec["statistic_matches"].items():
                for g in gs:
                    print(f"{rev} {kind}: {g['matrices']} same raw {g['same_raw']}, same multiset {g['same_multiset']}",
                          flush=True)
    if args.scaled_copies:
        for rev in args.revisions:
            rec = report["revisions"][rev]
            rec["scaled_copies"] = sc = scaled_copies(rev, rec["commit"])
            out.write_text(json.dumps(report, indent=1))
            print(f"{rev}: {len(sc['pairs'])} pairs with |corr| > {COPY_CORR}; max |corr| of the others "
                  f"{sc['max_abs_corr_other_pairs']:.4f}", flush=True)
            for q in sc["other_pairs_above_noise"]:
                print(f"  partial: {q['a']} ~ {q['b']} corr {q['corr']:.4f}, scale {q['scale']:.6g}, "
                      f"shared {q['shared_fraction']:.4f}", flush=True)
            for q in sc["pairs"]:
                print(f"  {q['a']} = {q['scale']:.6g} x {q['b']} (corr {q['corr']:.6f}, residual "
                      f"{q['max_rel_residual']:.2e})", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

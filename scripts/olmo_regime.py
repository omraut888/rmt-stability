"""OLMo regime check (PREREGISTRATION.md, Amendment 4, A4.6 (iii)): exploratory and descriptive.

allenai/OLMo-1B-0724-hf at step0-tokens0B, step727000-tokens1524B,
step1454000-tokens3048B and main. For every matrix (per layer q, k, v, o: 2048 x
2048; gate, up, down: 2048 x 8192 after orientation), bulk KS (gate a),
bulk-vector IPR (gate b), the TW99 outlier count r and the entry excess
kurtosis, with (a) and (b) pass flags, as regime_trajectory.matrix_stats.

The thresholds for 2048 x 2048 and 2048 x 8192 must exist first
(derive_regime_thresholds.py --shapes 2048x2048 2048x8192); without them the
script refuses to start, so no OLMo gate is evaluated before they are derived.

Streamed (scripts/streaming.py): each checkpoint's config, shard index and
safetensors shards are downloaded after a free-disk check, analysed, and
deleted. Resumable per checkpoint; the commit sha is recorded.
--load-only (smoke tests) loads and checks matrices without computing any statistic.

Outputs in results/exploratory/: olmo_full.json (every matrix; ignored by git)
and summary_olmo.json (per type and checkpoint; tracked).
"""
import argparse
import json
import time
from pathlib import Path

from safetensors import safe_open

import numpy as np

from derive_regime_thresholds import load_thresholds
from regime_trajectory import STATS, matrix_stats
from rmt.mp import orient
from streaming import streamed

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"
REPO = "allenai/OLMo-1B-0724-hf"
REVISIONS = ["step0-tokens0B", "step727000-tokens1524B", "step1454000-tokens3048B", "main"]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
NAMES = {t: f"self_attn.{t}_proj" for t in "qkvo"} | {t: f"mlp.{t}_proj" for t in ("gate", "up", "down")}
SHAPES = ["2048x2048", "2048x8192"]


def wanted(f):
    return f in ("config.json", "model.safetensors.index.json") or f.endswith(".safetensors")


def matrices(folder, shards=None):
    """Yield (type, layer, oriented float64 matrix) from the checkpoint's shards (all, or those named)."""
    cfg = json.loads((folder / "config.json").read_text())
    weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}
    try:
        for i in range(cfg["num_hidden_layers"]):
            for t in TYPES:
                name = f"model.layers.{i}.{NAMES[t]}.weight"
                shard = weight_map[name]
                if shards is not None and shard not in shards:
                    continue
                if shard not in handles:
                    handles[shard] = safe_open(folder / shard, "np")
                yield t, i, orient(handles[shard].get_tensor(name).astype("float64"))[0]
    finally:
        handles.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--revisions", nargs="+", default=REVISIONS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--load-only", action="store_true", help="smoke tests: download, load and check shapes; no statistics")
    p.add_argument("--shards", nargs="+", help="smoke tests only: download only these shards")
    args = p.parse_args()
    if not args.load_only:
        thresholds = load_thresholds(SHAPES)  # refuses (FileNotFoundError) before any OLMo statistic
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_path, summary_path = args.out_dir / "olmo_full.json", args.out_dir / "summary_olmo.json"
    full = json.loads(full_path.read_text()) if full_path.exists() and not args.load_only else {}
    keep = wanted if not args.shards else (lambda f: f in ("config.json", "model.safetensors.index.json")
                                           or f in args.shards)
    t0 = time.time()
    for rev in args.revisions:
        if rev in full:
            print(f"{rev}: done before, skipped", flush=True)
            continue
        tc = time.time()
        with streamed(REPO, rev, keep) as (folder, info):
            cfg = json.loads((folder / "config.json").read_text())
            cells = {}
            for t, i, Y in matrices(folder, args.shards):
                shape = f"{Y.shape[0]}x{Y.shape[1]}"
                if args.load_only:
                    cells[f"{t}/{i}"] = dict(type=t, layer=i, shape=shape)
                    continue
                c = cells[f"{t}/{i}"] = dict(type=t, layer=i, **matrix_stats(Y, thresholds[shape]))
                print(f"{rev} {t:<5} layer {i:2d} | bulk KS {c['bulk_ks']:.4f} ({'pass' if c['pass_a'] else 'FAIL'})"
                      f" | bulk IPR {c['bulk_ipr']:.3f} ({'pass' if c['pass_b'] else 'FAIL'}) | r {c['r_tw99']:3d}"
                      f" | kurt {c['excess_kurtosis']:7.2f}", flush=True)
        rec = dict(**info, n_layers=cfg["num_hidden_layers"], matrices=cells,
                   analyse_s=round(time.time() - tc - info["download_s"], 1))
        print(f"{rev}: {info['bytes'] / 1e9:.2f} GB in {info['download_s']:.0f}s, {len(cells)} matrices "
              f"{sorted({c['shape'] for c in cells.values()})}, analysed in {rec['analyse_s']:.0f}s", flush=True)
        if args.load_only:
            continue
        full[rev] = rec
        full_path.write_text(json.dumps(full))
        revs = [r for r in REVISIONS if r in full]
        layers = list(range(full[revs[0]]["n_layers"]))
        summary = summarize_by_type({r: full[r]["matrices"] for r in revs}, layers, revs)
        summary_path.write_text(json.dumps(dict(repo=REPO, revisions={r: full[r]["sha"] for r in revs},
                                                thresholds={s: thresholds[s] for s in SHAPES}, summary=summary),
                                           indent=1))
    print("\nsummary")
    print(f"olmo: {len(args.revisions)} revisions, {time.time() - t0:.0f}s")


def summarize_by_type(cells, layers, revs):
    """Per type and checkpoint: median, min, max over layers and the pass counts (as regime_trajectory.summarize)."""
    out = {}
    for t in TYPES:
        out[t] = {}
        for rev in revs:
            c = [cells[rev][f"{t}/{i}"] for i in layers]
            row = {s: dict(median=float(np.median([x[s] for x in c])), min=float(min(x[s] for x in c)),
                           max=float(max(x[s] for x in c)), per_layer=[x[s] for x in c]) for s in STATS}
            row.update(pass_a=sum(x["pass_a"] for x in c), pass_b=sum(x["pass_b"] for x in c),
                       pass_ab=sum(x["pass_a"] and x["pass_b"] for x in c))
            out[t][rev] = row
    return out


if __name__ == "__main__":
    main()

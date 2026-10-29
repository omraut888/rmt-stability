"""PolyPythia regime check (PREREGISTRATION.md, Amendment 4, A4.6 (ii)): exploratory and descriptive.

For EleutherAI/pythia-{70m,160m,410m}-seed{1..9} at steps 0, 1000, 8000, 36000,
72000 and 143000: for every matrix, bulk KS (gate a), bulk-vector IPR (gate b),
the TW99 outlier count r and the entry excess kurtosis, with (a) and (b) pass
flags from the existing thresholds for the shape, exactly as
regime_trajectory.matrix_stats computes them for seed 0.

Streamed (scripts/streaming.py): each checkpoint (config.json and the fp16
pytorch_model.bin these repos publish) is downloaded after a free-disk check,
analysed, and deleted before the next. Only the statistics are kept. Resumable:
a checkpoint already in the full record is skipped. The revision's commit sha is
recorded.

Outputs in results/exploratory/: polypythia_full.json (every matrix; ignored by
git) and summary_polypythia.json (per size, type and checkpoint: pass counts per
seed and in total, median, min and max over seeds and layers; tracked).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from derive_regime_thresholds import load_thresholds
from pythia import REVISIONS, TYPES, load_layer, shapes
from regime_trajectory import STATS, matrix_stats
from streaming import streamed

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"
SIZES = ["70m", "160m", "410m"]
SEEDS = list(range(1, 10))
FILES = ["config.json", "pytorch_model.bin"]


class TorchState:
    """A pytorch_model.bin state dict behind the get_tensor interface of safetensors (as load_layer expects)."""

    def __init__(self, path):
        self.sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    def get_tensor(self, name):
        return self.sd[name].float().numpy()


def analyse(folder, thresholds):
    cfg = json.loads((folder / "config.json").read_text())
    th = thresholds or load_thresholds(shapes(cfg))
    f = TorchState(folder / "pytorch_model.bin")
    cells = {}
    for i in range(cfg["num_hidden_layers"]):
        for t, Y in load_layer(f, i, cfg["num_attention_heads"]).items():
            cells[f"{t}/{i}"] = dict(type=t, layer=i, **matrix_stats(Y, th[f"{Y.shape[0]}x{Y.shape[1]}"]))
    return cfg, cells


def summarize(full):
    out = {}
    for key, rec in full.items():
        size, seed, rev = key.split("/")
        for t in TYPES:
            c = [v for v in rec["matrices"].values() if v["type"] == t]
            row = out.setdefault(size, {}).setdefault(t, {}).setdefault(rev, dict(per_seed={}, _cells=[]))
            row["per_seed"][seed] = dict(pass_a=sum(x["pass_a"] for x in c), pass_b=sum(x["pass_b"] for x in c),
                                         pass_ab=sum(x["pass_a"] and x["pass_b"] for x in c), n_layers=len(c))
            row["_cells"] += c
    for size in out.values():
        for t in size.values():
            for row in t.values():
                c = row.pop("_cells")
                for s in STATS:
                    row[s] = dict(median=float(np.median([x[s] for x in c])), min=float(min(x[s] for x in c)),
                                  max=float(max(x[s] for x in c)))
                for k in ("pass_a", "pass_b", "pass_ab", "n_layers"):
                    row[k] = sum(v[k] for v in row["per_seed"].values())
                row["n_seeds"] = len(row["per_seed"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", nargs="+", default=SIZES)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--revisions", nargs="+", default=REVISIONS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_path, summary_path = args.out_dir / "polypythia_full.json", args.out_dir / "summary_polypythia.json"
    full = json.loads(full_path.read_text()) if full_path.exists() else {}
    thresholds = load_thresholds()
    t0, done = time.time(), 0
    todo = [(s, k, r) for s in args.sizes for k in args.seeds for r in args.revisions if f"{s}/seed{k}/{r}" not in full]
    print(f"{len(todo)} checkpoints to stream, {len(full)} already done", flush=True)
    for size, seed, rev in todo:
        repo = f"EleutherAI/pythia-{size}-seed{seed}"
        tc = time.time()
        with streamed(repo, rev, FILES) as (folder, info):
            cfg, cells = analyse(folder, thresholds)
        ab = sum(c["pass_a"] and c["pass_b"] for c in cells.values())
        full[f"{size}/seed{seed}/{rev}"] = dict(**info, n_layers=cfg["num_hidden_layers"], matrices=cells,
                                                analyse_s=round(time.time() - tc - info["download_s"], 1))
        full_path.write_text(json.dumps(full))
        summary_path.write_text(json.dumps(dict(thresholds="results/synthetic/regime_thresholds*.json",
                                                n_checkpoints=len(full), summary=summarize(full)), indent=1))
        done += 1
        print(f"{repo}@{rev}: {info['bytes'] / 1e6:.0f} MB in {info['download_s']:.0f}s, analysed in "
              f"{full[f'{size}/seed{seed}/{rev}']['analyse_s']:.0f}s, (a)+(b) {ab}/{len(cells)} | "
              f"{done}/{len(todo)}", flush=True)
    print("\nsummary")
    print(f"polypythia: {done} checkpoints streamed this run, {len(full)} in total, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

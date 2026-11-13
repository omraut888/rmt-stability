"""Does the A9.7 (v) restart rule flag normal training? A check on the Stage 1 models, before A9.11.

Pythia-70M, 160M and 410M (seed 0), from the local Hugging Face cache (the F32
safetensors Stage 1 read; nothing is downloaded), at every cached checkpoint
(step0, 1000, 8000, 36000, 72000, 143000). No weights of Pythia-1B to 12B are read.

For every matrix of the A9.9 restart set (Q, K, V per head and mlp.dense_h_to_4h,
oriented m <= n, float64), its sketch cosine with its own step0 on the A9.9
positions (step0_extension.sketch_positions), and per checkpoint the median over
the set, as restart_rule.restart_check computes it (embed_in descriptive). The
output projections and per-type medians are recorded too. Only cosines are
computed: no regime, gate or H7 statistic.

Output: results/extension/restart_rule_stage1_check.json (refuses to overwrite).
"""
import json
from pathlib import Path

import numpy as np

from pythia import TYPES, config, load_layer, open_rev
from restart_rule import EMBED, RESTART_TYPES, restart_check, sketch_cosine
from step0_extension import sketch_positions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "extension" / "restart_rule_stage1_check.json"
MODELS = ["70m", "160m", "410m"]
REVS = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]


def sketches(model, rev, cfg):
    pos, out = {}, {}
    with open_rev(model, rev) as f:
        for i in range(cfg["num_hidden_layers"]):
            for t, Y in load_layer(f, i, cfg["num_attention_heads"]).items():
                shape = Y.shape
                pos.setdefault(shape, sketch_positions(*shape))
                out[f"{t}/{i}"] = Y[pos[shape]]
        E = f.get_tensor(EMBED).astype(np.float64)
        r, c = sketch_positions(*E.shape)
        out[EMBED] = E[r, c]
    return out


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    res = {}
    for model in MODELS:
        cfg = config(model)
        ref = sketches(model, "step0", cfg)
        res[model] = {}
        for rev in REVS[1:]:
            sk = sketches(model, rev, cfg)
            cos = {k: sketch_cosine(ref[k], v) for k, v in sk.items()}
            rc = restart_check(cos, cfg["num_hidden_layers"])
            by_type = {t: float(np.median([v for k, v in cos.items() if k.split("/")[0] == t])) for t in TYPES}
            res[model][rev] = dict(median=rc["median"], n=rc["n"], restart_by_a9_7_v=rc["above_threshold"],
                                   embed_in_cosine=rc["embed_in_cosine"], median_by_type=by_type,
                                   min_restart_set=float(min(cos[k] for k in cos if k.split("/")[0] in RESTART_TYPES)),
                                   max_restart_set=float(max(cos[k] for k in cos if k.split("/")[0] in RESTART_TYPES)),
                                   cosines=cos)
            print(f"pythia-{model} {rev:<10} median {rc['median']:.4f} over {rc['n']} "
                  f"[{res[model][rev]['min_restart_set']:.4f}, {res[model][rev]['max_restart_set']:.4f}]"
                  f" -> {'RESTART' if rc['above_threshold'] else 'no restart'} under A9.7 (v); embed_in {rc['embed_in_cosine']:.4f};"
                  f" by type " + ", ".join(f"{t} {v:.3f}" for t, v in by_type.items()), flush=True)
    OUT.write_text(json.dumps(dict(purpose="A9.11: does the A9.7 (v) rule flag normal training?", revisions=REVS,
                                   sketch="step0_extension.sketch_positions (A9.9)", models=res), indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

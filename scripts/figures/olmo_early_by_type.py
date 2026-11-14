"""Figure (appendix): early OLMo-1B-0724, fraction of layers passing gate (a) by matrix type.

Reads
  results/extension/olmo_early_<rev>.json    the 31 A9.7 (iv) checkpoints, step1000 to step30000
  results/exploratory/summary_olmo.json      step 0 (per-layer bulk KS and thresholds, A4.6 (iii))
No weights are read.

  olmo_early_by_type.pdf  one panel per matrix type (q, k, v, o, gate, up, down): the fraction of the 16
                  layers whose bulk KS at the median sigma_hat is at most its shape's (a)
                  threshold, against training tokens. Step 0 is drawn at 0 tokens. The dashed
                  line marks one half.
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np

import style as S

TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
LABEL = {"q": "q", "k": "k", "v": "v", "o": "attn. output", "gate": "MLP gate", "up": "MLP up",
         "down": "MLP down"}


def tokens(rev):
    return float(re.search(r"tokens(\d+)B", rev).group(1))


def main():
    S.setup()
    meta = json.loads((S.RESULTS / "extension" / "hf_meta.json").read_text())
    revs = sorted(meta["olmo"]["allenai/OLMo-1B-0724-hf"]["early_branches"], key=lambda r: int(r[4:].split("-")[0]))
    revs = [r for r in revs if not r.startswith("step0-")]
    assert len(revs) == 31, len(revs)
    frac = {t: [] for t in TYPES}
    for r in revs:
        pc = S.load(f"extension/olmo_early_{r}.json")["pass_counts"]
        for t in TYPES:
            frac[t].append(pc[t]["pass_a"] / pc[t]["n"])
    s0 = S.load("exploratory/summary_olmo.json")
    for t in TYPES:
        shape = "2048x2048" if t in ("q", "k", "v", "o") else "2048x8192"
        v = np.array(s0["summary"][t]["step0-tokens0B"]["bulk_ks"]["per_layer"])
        frac[t].insert(0, float(np.mean(v <= s0["thresholds"][shape]["ks_q99"])))
    x = [0.0] + [tokens(r) for r in revs]

    fig, axes = plt.subplots(2, 4, figsize=(S.FULL_WIDTH, 2.9), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, t in zip(axes.flat, TYPES):
        ax.axhline(0.5, color=S.INK, lw=0.6, ls="--", zorder=1)
        ax.plot(x, frac[t], lw=0.9, ms=2.6, **S.OLMO_STYLE, zorder=3)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(-2, 64)
        ax.set_xticks([0, 20, 40, 60])
        S.panel_label(ax, LABEL[t], x=0.97, y=0.97, ha="right", va="top")
    axes.flat[-1].set_visible(False)
    for ax in list(axes[-1][:3]) + [axes[0][3]]:
        ax.set_xlabel("training tokens (billions)")
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction passing (a)")
    S.save(fig, "olmo_early_by_type.pdf")


if __name__ == "__main__":
    main()

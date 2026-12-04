"""Figure 1 (teaser): the trap, the regime failure and H5, in one row.

Reads only committed results JSONs; no weights are read.
  results/synthetic/synthetic_validation_rho.json   (a) scripts/validate_rho.py
  results/stage1/summary_trajectory_<size>.json      (b) scripts/regime_trajectory.py
  results/h5/analysis_160m.json                      (c) scripts/analyze_h5.py

  teaser.pdf  (a) synthetic, 768 x 3072: bottom-40 windowed overlap (w = 2) over the
              independent-noise baseline (4.925/m, truncated windows) against the true noise correlation rho, mean over the
              3 data seeds (amber), with the rho-null mean (violet) and the baseline at 1
              (grey). The same quantities as trap.pdf (a).
              (b) Pythia-70M/160M/410M, seed 0: median over all matrices of bulk KS over
              its shape's bulk-fit threshold, against training step; dashed line at 1.
              The medians of regime_trajectory.pdf, without the IQR band.
              (c) Pythia-160M, step143000, 100% dose, y-axis in percent: per matrix type, the median over
              layers of each unit's relative perplexity increase (exp of the 3-draw mean
              NLL change, minus 1), under bulk randomization and subspace-matched noise.
              The values of tab:h5-effects; colours and markers as h5_effects.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S
from h5_effects import INT_STYLE
from regime_trajectory import load as load_trajectory
from trap import synthetic

H5_INTERVENTIONS = ["bulk", "subspace"]
H5_LABEL = {"bulk": "bulk rand.", "subspace": "subspace noise"}
TYPE_SHORT = {"Q": "Q", "K": "K", "V": "V", "attention.dense": "attn. out",
              "mlp.dense_h_to_4h": "MLP up", "mlp.dense_4h_to_h": "MLP down"}


def h5_medians():
    """{intervention: [median over layers of rel_increase, per type in S.TYPES]}."""
    units = S.load("h5/analysis_160m.json")["results"]["step143000"]["units"]
    out = {}
    for x in H5_INTERVENTIONS:
        out[x] = [float(np.median([u["effect"][x]["rel_increase"] for k, u in units.items()
                                   if k.split("/")[0] == t])) for t in S.TYPES]
    return out


def main():
    S.setup()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(S.FULL_WIDTH, 2.0), constrained_layout=True)

    # (a) the trap
    x, obs, null_mean, _ = synthetic()
    mean_obs = obs.mean(0)
    a.axhline(1.0, color=S.GREY_DARK, lw=0.6, zorder=1)
    a.annotate("independent-\nnoise baseline", (1.0, 1.0), xycoords=("axes fraction", "data"), xytext=(-2, 2),
               textcoords="offset points", fontsize=6.5, color=S.GREY_DARK, ha="right", va="bottom", multialignment="right")
    a.plot(x, null_mean, color=S.VIOLET, lw=1.2, label=r"$\rho$-null mean", zorder=2)
    a.plot(x, mean_obs, ls="none", marker="o", ms=3.5, mfc=S.AMBER, mec="white", mew=0.4,
           label="observed", zorder=3)
    for rho in (0.8, 0.95):
        i = int(np.argmin(np.abs(x - rho)))
        v = mean_obs[i]
        a.annotate(f"{v:.1f}$\\times$" if v < 10 else f"{v:.0f}$\\times$", (x[i], v),
                   xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                   fontsize=6.5, color=S.INK)
    a.set_yscale("log")
    a.set_xlim(-0.03, 1)
    a.set_xlabel(r"noise correlation $\rho$")
    a.set_ylabel("bottom-40 overlap /\nindependent-noise baseline")
    a.legend(loc="upper left", handletextpad=0.3)

    # (b) the regime failure
    data = {m: load_trajectory(m) for m in S.MODELS}
    revs = data[S.MODELS[0]][0]
    assert all(d[0] == revs for d in data.values()), "models have different revisions"
    xs = [S.step_x(r) for r in revs]
    for m, (_, ratios) in data.items():
        med = np.median(np.vstack([ratios[t] for t in S.TYPES]), axis=0)
        b.plot(xs, med, label=S.MODEL_LABEL[m].removeprefix("Pythia-"), **S.MODEL_STYLE[m])
    S.gate_line(b)
    b.set_yscale("log")
    S.step_axis(b)
    b.set_xlabel("training step")
    b.set_ylabel("bulk KS / bulk-fit threshold")
    b.legend(loc="upper left", handletextpad=0.3)

    # (c) H5
    med = h5_medians()
    pos = np.arange(len(S.TYPES))
    for j in pos:
        c.plot([j - 0.12, j + 0.12], [med["bulk"][j], med["subspace"][j]], color=S.GREY, lw=0.5, zorder=1)
    for x_, off in zip(H5_INTERVENTIONS, (-0.12, 0.12)):
        st = INT_STYLE[x_]
        c.plot(pos + off, med[x_], ls="none", ms=3.5, mew=0.6, label=H5_LABEL[x_], zorder=3,
               **{k: v for k, v in st.items() if k != "color"})
    c.set_yscale("log")
    c.set_xticks(pos)
    c.set_xticklabels([TYPE_SHORT[t] for t in S.TYPES], rotation=40, ha="right", rotation_mode="anchor")
    c.set_xlim(-0.6, len(S.TYPES) - 0.4)
    c.set_yticks([0.03, 0.1, 0.3, 1.0])
    c.set_yticklabels(["3%", "10%", "30%", "100%"])
    c.yaxis.set_minor_formatter(plt.NullFormatter())
    c.set_ylabel("perplexity increase")
    c.legend(loc="lower right", handletextpad=0.3)

    for ax, letter in zip((a, b, c), "abc"):
        S.panel_label(ax, f"({letter})", x=-0.3, y=1.06)
    S.save(fig, "teaser.pdf")


if __name__ == "__main__":
    main()

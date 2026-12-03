"""Figure: the correlated-noise trap, synthetic and real.

Reads
  results/exploratory/trap_exact_floor.json  (scripts/trap_exact_floor.py: the raw overlaps of
      results/synthetic/synthetic_validation_rho.json and results/exploratory/trap_real_data.json
      divided by the exact iid floor, rmt.overlap.iid_floor = 4.925/m for 40 directions, w = 2)
No weights are read.

  trap.pdf          (a) synthetic, 768 x 3072, 6 spikes: windowed overlap (w = 2) of
                    the bottom 40 directions between two copies, divided by the iid
                    floor (4.925/m), against the true noise correlation rho. Observed
                    per data seed (amber), the rho-calibrated null mean and its 97.5%
                    value (violet), the iid floor (grey).
                    (b) real weights, Pythia-70M/160M/410M, step72000 vs step143000:
                    the same ratio per matrix against the union-subspace rho_hat. The
                    synthetic observed mean from (a) is repeated as a thin amber line,
                    labelled in the panel as scale only and not a null for these weights:
                    it is for one shape, and no rho-null is run on real weights
                    (A4.6 (i), A2.3 (iii)). rho_hat is the correlation between the two
                    checkpoints' residuals after projecting out their top-r subspaces.
  trap_by_type.pdf  appendix: panel (b), one panel per matrix type.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S


def synthetic():
    """(rho, observed / floor per seed x rho, null mean / floor, null 97.5% / floor), exact floor."""
    d = S.load("exploratory/trap_exact_floor.json")["synthetic"]
    rhos = d["rhos"]
    x = np.array([float(r) for r in rhos])
    obs = np.array([d["by_rho"][r]["obs_over_floor"] for r in rhos]).T
    null_mean = np.array([np.mean(d["by_rho"][r]["null_mean_over_floor"]) for r in rhos])
    null_hi = np.array([d["by_rho"][r]["mean_null_hi"] for r in rhos])
    return x, obs, null_mean, null_hi


def real():
    d = S.load("exploratory/trap_exact_floor.json")["real"]["models"]
    return {m: list(d[m]["matrices"].values()) for m in S.MODELS}


def draw_real(ax, recs, syn, types=None):
    x, obs, _, _ = syn
    ax.plot(x, obs.mean(0), color=S.AMBER, lw=0.8, zorder=2, label="synthetic curve from (a): scale only,\nnot a null for these weights")
    for m in S.MODELS:
        pts = [r for r in recs[m] if types is None or r["type"] in types]
        st = S.MODEL_STYLE[m]
        ax.scatter([p["rho_hat"] for p in pts], [p["obs_over_floor"] for p in pts], s=7,
                   marker=st["marker"], facecolor="none", edgecolor=st["color"], lw=0.6,
                   label=S.MODEL_LABEL[m], zorder=3)
    ax.axhline(1.0, color=S.GREY_DARK, lw=0.6, zorder=1)
    ax.set_yscale("log")
    ax.set_xlim(0, 1)


def main():
    S.setup()
    syn = synthetic()
    recs = real()

    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.1), constrained_layout=True)
    x, obs, null_mean, null_hi = syn
    a.axhline(1.0, color=S.GREY_DARK, lw=0.6, zorder=1)
    a.annotate("independent-noise baseline", (1.0, 1.0), xycoords=("axes fraction", "data"), xytext=(-2, 2),
               textcoords="offset points", fontsize=6.5, color=S.GREY_DARK, ha="right", va="bottom")
    a.plot(x, null_mean, color=S.VIOLET, lw=1.2, label=r"$\rho$-null mean", zorder=2)
    a.plot(x, null_hi, color=S.VIOLET, lw=0.8, ls="--", label=r"$\rho$-null 97.5%", zorder=2)
    for i, row in enumerate(obs):
        a.plot(x, row, ls="none", marker="o", ms=3.5, mfc=S.AMBER, mec="white", mew=0.4,
               label="observed (3 seeds)" if i == 0 else None, zorder=3)
    a.set_yscale("log")
    a.set_xlim(-0.03, 1)
    a.set_xlabel(r"noise correlation $\rho$")
    a.set_ylabel("bottom-40 overlap / baseline")
    a.legend(loc="upper left")
    S.panel_label(a, "(a)", x=-0.2, y=1.04)

    draw_real(b, recs, syn)
    b.set_xlabel(r"correlation of projected residuals $\hat\rho$")
    b.legend(loc="upper left", handletextpad=0.3)
    b.set_ylim(a.get_ylim()[0], None)
    S.panel_label(b, "(b)", x=-0.2, y=1.04)
    S.save(fig, "trap.pdf")

    fig, axes = plt.subplots(2, 3, figsize=(S.FULL_WIDTH, 3.3), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, t in zip(axes.flat, S.TYPES):
        draw_real(ax, recs, syn, types={t})
        S.panel_label(ax, S.TYPE_LABEL[t], x=0.04)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\hat\rho$")
    for ax in axes[:, 0]:
        ax.set_ylabel("overlap / baseline")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    S.save(fig, "trap_by_type.pdf")


if __name__ == "__main__":
    main()

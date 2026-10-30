"""Figure: H5 effect sizes per matrix type, with draw-level spread (Pythia-160M step143000).

Reads results/h5/draw_level.json (scripts/h5_draw_level.py; A5.4). No weights are read,
and no significance is shown: A5.4 is descriptive, and the A4.4 per-unit bootstrap is
anticonservative (A5.3, see aa_rates.pdf).

  h5_effects.pdf  one panel per matrix type. For every unit (one type in one layer) and
                  each 100%-dose intervention (bulk randomization, subspace-matched noise,
                  isotropic noise, at matched Frobenius norm): the relative perplexity
                  increase exp(mean_w Delta) - 1, as the mean over the 3 draws (marker) and
                  the range of the 3 draws (vertical bar). Thin lines join one unit across
                  the three interventions; units are spread horizontally by layer. Under the
                  noise hypothesis bulk randomization should do no more damage than subspace
                  noise (A4.2), so H5's D > 0 is a line falling from left to middle.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

SCOPE = "160m/step143000"
INTERVENTIONS = ["bulk", "subspace", "isotropic"]
INT_LABEL = {"bulk": "bulk\nrand.", "subspace": "subspace\nnoise", "isotropic": "isotropic\nnoise"}
INT_STYLE = {
    "bulk": dict(marker="o", mfc=S.GREY_DARK, mec=S.GREY_DARK, color=S.GREY_DARK),
    "subspace": dict(marker="s", mfc=S.VIOLET, mec=S.VIOLET, color=S.VIOLET),
    "isotropic": dict(marker="^", mfc="white", mec=S.VIOLET, color=S.VIOLET),
}


def main():
    S.setup()
    res = S.load("h5/draw_level.json")["results"][SCOPE]
    assert res["status"] == "complete", f"{SCOPE} is {res['status']}"
    units = res["units"]

    fig, axes = plt.subplots(2, 3, figsize=(S.FULL_WIDTH, 3.6), sharey=True, constrained_layout=True)
    for ax, t in zip(axes.flat, S.TYPES):
        keys = sorted((k for k in units if k.split("/")[0] == t), key=lambda k: int(k.split("/L")[1]))
        offs = np.linspace(-0.28, 0.28, len(keys))
        for off, k in zip(offs, keys):
            draws = units[k]["rel_increase_draws"]
            means = [np.mean(draws[i]) for i in INTERVENTIONS]
            xs = [j + off for j in range(len(INTERVENTIONS))]
            ax.plot(xs, means, color=S.GREY, lw=0.4, zorder=1)
            for x, i, mu in zip(xs, INTERVENTIONS, means):
                st = INT_STYLE[i]
                ax.plot([x, x], [min(draws[i]), max(draws[i])], color=st["color"], lw=0.7, zorder=2)
                ax.plot([x], [mu], ls="none", ms=2.6, mew=0.5, zorder=3,
                        **{a: b for a, b in st.items() if a != "color"})
        ax.set_yscale("log")
        ax.set_xticks(range(len(INTERVENTIONS)))
        ax.set_xticklabels([INT_LABEL[i] for i in INTERVENTIONS], fontsize=6.5)
        ax.set_xlim(-0.5, len(INTERVENTIONS) - 0.5)
        S.panel_label(ax, S.TYPE_LABEL[t], x=0.97, ha="right")
    for ax in axes[:, 0]:
        ax.set_ylabel("relative perplexity increase")
    S.save(fig, "h5_effects.pdf")


if __name__ == "__main__":
    main()

"""Figure: the H6 and H7 outcomes per model, observed counts against the required counts.

Reads results/extension/h6_h7.json (scripts/h6_h7.py; A10.1, A10.2). No weights are read.

  h6_h7_outcome.pdf  two panels, H6 and H7. One row per model (1B to 12B). The fraction of the
                     model's matrices that fail is a dot, filled where the criterion holds and
                     open where it does not; the required count is a vertical bar; the counts are
                     written beside each row. 2.8B has no dot and is labelled "not counted" (A9.3, A9.10.3).
"""
import matplotlib.pyplot as plt

import style as S

MODELS = ["1b", "1.4b", "2.8b", "6.9b", "12b"]
N = {"1b": 96, "1.4b": 144, "2.8b": 192, "6.9b": 192, "12b": 216}  # A9.5, A9.6 tables


def main():
    S.setup()
    d = S.load("extension/h6_h7.json")
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 1.9), sharey=True, constrained_layout=True)
    for ax, h, title in zip(axes, ("H6", "H7"), ("H6: fail best-case (a) at steps 72000 and 143000",
                                                 "H7: fail (a) at step 1000")):
        for i, m in enumerate(MODELS):
            r = d["models"][m][h]
            n = d["models"][m].get("n_matrices") or N[m]
            y = len(MODELS) - 1 - i
            ax.plot([r["required"] / n] * 2, [y - 0.28, y + 0.28], color=S.INK, lw=1.0, zorder=2)
            if r["n_fail"] is None:
                ax.text(0.02, y, "not counted", va="center", ha="left", fontsize=6.5, color=S.GREY_DARK)
                text = f"needs {r['required']}"
            else:
                st = S.ALL_STYLE[m]
                ax.plot([r["n_fail"] / n], [y], ls="none", marker="o", ms=5, mew=1.0, color=st["color"],
                        mfc=st["color"] if r["meets"] else "white", zorder=3, clip_on=False)
                text = f"{r['n_fail']}/{n}, needs {r['required']}"
            ax.text(1.07, y, text, va="center", ha="left", fontsize=6.5, color=S.INK,
                    transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 1.0)
        ax.spines["left"].set_position(("outward", 2))
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        ax.set_xlabel("fraction of matrices failing")
        S.panel_label(ax, title, x=0.0, y=1.08)
        kept = sum(d["models"][m][h]["meets"] for m in MODELS)
        ax.text(0.0, -0.36, f"{h} {'supported' if d[h]['verdict'].startswith('SUPPORTED') else 'fails'}: "
                f"criterion holds in {kept} of 5 (needs 4)", transform=ax.transAxes, fontsize=6.5, color=S.INK)
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([f"Pythia-{S.ALL_LABEL[m]}" for m in reversed(MODELS)])
    handles = [plt.Line2D([], [], ls="none", marker="o", color=S.INK, mfc=S.INK, label="criterion holds"),
               plt.Line2D([], [], ls="none", marker="o", color=S.INK, mfc="white", label="not met"),
               plt.Line2D([], [], color=S.INK, lw=1.0, label="required")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    S.save(fig, "h6_h7_outcome.pdf")


if __name__ == "__main__":
    main()

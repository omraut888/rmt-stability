"""Figure: the H6 and H7 outcomes per model, observed counts against the required counts.

Reads results/extension/h6_h7.json (scripts/h6_h7.py; A10.1, A10.2). No weights are read.

  h6_h7_outcome.pdf  two panels, (a) H6 and (b) H7. One row per model (1B to 12B). The fraction of the
                     model's matrices that fail is a dot, filled where the criterion holds and
                     open where it does not; the required count is a vertical bar; the counts are
                     written beside each row (12B's H6 count labelled as the original A9.5 boundary count). 2.8B has no dot and is labelled "step 0 failed" (A9.3, A9.10.3).
"""
import matplotlib.pyplot as plt

import style as S

MODELS = ["1b", "1.4b", "2.8b", "6.9b", "12b"]
N = {"1b": 96, "1.4b": 144, "2.8b": 192, "6.9b": 192, "12b": 216}  # A9.5, A9.6 tables


def main():
    S.setup()
    d = S.load("extension/h6_h7.json")
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.0), sharey=True, constrained_layout=True)
    for ax, h, letter in zip(axes, ("H6", "H7"), ("(a)", "(b)")):
        for i, m in enumerate(MODELS):
            r = d["models"][m][h]
            n = d["models"][m].get("n_matrices") or N[m]
            y = len(MODELS) - 1 - i
            ax.plot([r["required"] / n] * 2, [y - 0.28, y + 0.28], color=S.INK, lw=1.0, zorder=2)
            if r["n_fail"] is None:
                ax.text(0.02, y, "step 0 failed", va="center", ha="left", fontsize=6.5, color=S.GREY_DARK)
                text = f"needs {r['required']}"
            else:
                st = S.ALL_STYLE[m]
                ax.plot([r["n_fail"] / n], [y], ls="none", marker="o", ms=5, mew=1.0, color=st["color"],
                        mfc=st["color"] if r["meets"] else "white", zorder=3, clip_on=False)
                text = f"{r['n_fail']}/{n}, needs {r['required']}"
                if h == "H6" and m == "12b":  # A9.5 exact-edge boundary count; A11.0 count is in the caption
                    text = f"{r['n_fail']}/{n} (original boundary count), needs {r['required']}"
            ax.text(1.07, y, text, va="center", ha="left", fontsize=6.5, color=S.INK,
                    transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 1.0)
        ax.spines["left"].set_position(("outward", 2))
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        ax.set_xlabel("fraction of matrices failing")
        S.panel_label(ax, letter, x=-0.3 if letter == "(a)" else -0.06, y=1.1)
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([f"Pythia-{S.ALL_LABEL[m]}" for m in reversed(MODELS)])
    handles = [plt.Line2D([], [], ls="none", marker="o", color=S.INK, mfc=S.INK, label="criterion holds"),
               plt.Line2D([], [], ls="none", marker="o", color=S.INK, mfc="white", label="not met"),
               plt.Line2D([], [], color=S.INK, lw=1.0, label="required")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, columnspacing=2.0, handletextpad=0.4)
    S.save(fig, "h6_h7_outcome.pdf")


if __name__ == "__main__":
    main()

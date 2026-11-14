"""Figure (appendix): median sketch cosine with step 0 over the A9.9 restart set, all seven Pythia sizes.

Reads
  results/extension/restart_rule_stage1_check.json   70M, 160M, 410M at steps 1000 to 143000 (A9.11.1)
  results/extension/ext_<model>_<rev>.json            1B, 1.4B, 6.9B, 12B at steps 512, 1000, 36000,
                                                      72000 and 143000 (step0_cosine, A9.11.2)
No weights are read. Step 0 is 1 by definition and is drawn at x = 16, labelled 0.

  restart_cosine.pdf  one line per model; Stage 1 models dashed. The dashed horizontal line is the
                      0.9 level of condition (i). A restart needs (i) and a rise of more than 0.05
                      over the previous analysed checkpoint, (ii); no line rises anywhere.
"""
import matplotlib.pyplot as plt

import style as S

STEP0_X = 16
EXT_COS_REVS = ["step512", "step1000", "step36000", "step72000", "step143000"]


def main():
    S.setup()
    s1 = S.load("extension/restart_rule_stage1_check.json")
    fig, ax = plt.subplots(figsize=(S.HALF_WIDTH * 1.25, 2.2), constrained_layout=True)
    ax.axhline(0.9, color=S.INK, lw=0.6, ls="--", zorder=1)
    ax.annotate("0.9, condition (i)", (1.0, 0.9), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=S.INK)
    for m in S.ALL_MODELS:
        if m in S.STAGE1_MODELS:
            revs = [r for r in s1["revisions"] if r != "step0"]
            y = [s1["models"][m][r]["median"] for r in revs]
        else:
            revs = EXT_COS_REVS
            y = [S.ext_record(m, r)["step0_cosine"]["median"] for r in revs]
        x = [STEP0_X] + [S.step_x(r) for r in revs]
        ax.plot(x, [1.0] + y, ls="--" if m in S.STAGE1_MODELS else "-", lw=0.9, ms=3,
                label=f"Pythia-{S.ALL_LABEL[m]}", **S.ALL_STYLE[m], zorder=3)
    S.step_axis(ax, ticks=(1e2, 1e3, 1e4, 1e5), labels=("$10^2$", "$10^3$", "$10^4$", "$10^5$"),
                step0_x=STEP0_X)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("training step")
    ax.set_ylabel("median cosine with step 0")
    ax.legend(loc="lower left", ncol=2, fontsize=6.5, handlelength=2.2, columnspacing=0.8)
    S.save(fig, "restart_cosine.pdf")


if __name__ == "__main__":
    main()

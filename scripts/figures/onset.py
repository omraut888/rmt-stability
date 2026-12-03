"""Figure: onset of the gate-(a) failure by matrix type and model size.

Reads
  results/extension/ext_<model>_<rev>.json        1B, 1.4B, 6.9B, 12B at the nine A9.1 checkpoints
  results/stage1/summary_trajectory_<size>.json   70M, 160M, 410M at the six Stage 1 checkpoints
No weights are read. 2.8B is not shown (A9.3, A9.10.3).

  onset.pdf  one panel per matrix type: the fraction of layers failing gate (a) (bulk KS at the
             median sigma_hat above its shape's threshold) against training step. Extension models
             solid (6.9B and 12B slightly thicker); Stage 1 models (70M, 160M, 410M) dashed from
             step 1000, with step 0 as a marker only, since they have no checkpoints between. The
             vertical line marks step 1000, the H7 checkpoint; the horizontal line marks one half.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

THICK = {"6.9b", "12b"}  # slightly thicker lines, so the two larger models stand out
STEP0_X = 16  # steps 128 to 512 sit between 10^2 and 10^3, so step 0 goes further left


def ext_fail(model):
    out = {t: [] for t in S.TYPES}
    for rev in S.EXT_REVS:
        pc = S.ext_record(model, rev)["pass_counts"]
        for t in S.TYPES:
            out[t].append(1 - pc[t]["pass_a"] / pc[t]["n"])
    return [S.step_x(r) if r != "step0" else STEP0_X for r in S.EXT_REVS], out


def stage1_fail(model):
    revs = S.load(f"stage1/summary_trajectory_{model}.json")["settings"]["revisions"]
    out = {t: [] for t in S.TYPES}
    for rev in revs:
        r = S.stage1_ratios(model, rev)
        for t in S.TYPES:
            out[t].append(float(np.mean(np.array(r[t]) > 1.0)))
    return [S.step_x(r) if r != "step0" else STEP0_X for r in revs], out


def main():
    S.setup()
    data = {m: (stage1_fail(m) if m in S.STAGE1_MODELS else ext_fail(m)) for m in S.ALL_MODELS}
    fig, axes = plt.subplots(2, 3, figsize=(S.FULL_WIDTH, 3.4), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, t in zip(axes.flat, S.TYPES):
        ax.axvline(1000, color=S.GREY_DARK, lw=0.6, zorder=1)
        ax.axhline(0.5, color=S.INK, lw=0.6, ls="--", zorder=1)
        for m, (x, f) in data.items():
            st = S.ALL_STYLE[m]
            lw = 1.5 if m in THICK else 0.9
            if m in S.STAGE1_MODELS:
                # no checkpoints between step 0 and step 1000: the step-0 marker stands alone
                ax.plot(x[:1], f[t][:1], ls="none", ms=3, **st, zorder=3)
                ax.plot(x[1:], f[t][1:], ls="--", lw=lw, ms=3, label=f"Pythia-{S.ALL_LABEL[m]}", **st, zorder=3)
            else:
                ax.plot(x, f[t], ls="-", lw=lw, ms=3, label=f"Pythia-{S.ALL_LABEL[m]}", **st, zorder=3)
        S.step_axis(ax, ticks=(1e2, 1e3, 1e4, 1e5), labels=("$10^2$", "$10^3$", "$10^4$", "$10^5$"),
                    step0_x=STEP0_X)
        ax.set_ylim(-0.03, 1.03)
        S.panel_label(ax, S.TYPE_LABEL[t], x=0.97, y=0.06, ha="right", va="bottom")
    for ax in axes[-1]:
        ax.set_xlabel("training step")
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction failing\nbulk-fit test")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=7, handlelength=2.2, columnspacing=0.9)
    S.save(fig, "onset.pdf")


if __name__ == "__main__":
    main()

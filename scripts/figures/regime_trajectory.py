"""Figures: bulk KS (gate a) relative to its threshold against training step.

Reads results/stage1/summary_trajectory_<size>.json (scripts/regime_trajectory.py);
no weights are read. Each matrix's bulk KS is divided by the (a) threshold of
its shape (h x h for Q, K, V and attention.dense, h x 4h for the MLP types), so
1.0 is the bulk-fit threshold for every matrix.

  regime_trajectory.pdf          main figure, one panel: one line per model,
                                 the median over all matrices of that model,
                                 with an interquartile band.
  regime_trajectory_by_type.pdf  appendix, one panel per matrix type: the same
                                 lines and bands, over the layers of that type.

Step 0 cannot sit on a log axis, so it is drawn at x = 10^2 and labelled 0,
with a break mark on the x-axis. Both axes are log scale.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S


def load(model):
    """(revisions, {type: array layers x revisions of bulk KS / threshold})."""
    d = S.load(f"stage1/summary_trajectory_{model}.json")
    revs, ths = d["settings"]["revisions"], d["settings"]["thresholds"]
    square = {shape.split("x")[0] == shape.split("x")[1]: th["ks_q99"] for shape, th in ths.items()}
    ratios = {}
    for t in S.TYPES:
        thr = square[not t.startswith("mlp")]
        ratios[t] = np.array([d["summary"][t][r]["bulk_ks"]["per_layer"] for r in revs]).T / thr
    return revs, ratios


def draw(ax, x, data_by_model, gate_label=True):
    for model, v in data_by_model.items():
        q1, med, q3 = np.percentile(v, [25, 50, 75], axis=0)
        st = S.MODEL_STYLE[model]
        ax.fill_between(x, q1, q3, color=st["color"], alpha=0.18, lw=0)
        ax.plot(x, med, label=S.MODEL_LABEL[model], **st)
    S.gate_line(ax, label="bulk-fit threshold" if gate_label else None)
    ax.set_yscale("log")
    S.step_axis(ax)


def main():
    S.setup()
    data = {m: load(m) for m in S.MODELS}
    revs = data[S.MODELS[0]][0]
    assert all(d[0] == revs for d in data.values()), "models have different revisions"
    x = [S.step_x(r) for r in revs]
    ylabel = "bulk KS / threshold"

    fig, ax = plt.subplots(figsize=(S.HALF_WIDTH, 2.0), constrained_layout=True)
    draw(ax, x, {m: np.vstack([d[1][t] for t in S.TYPES]) for m, d in data.items()})
    ax.set_xlabel("training step")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")
    S.save(fig, "regime_trajectory.pdf")

    fig, axes = plt.subplots(2, 3, figsize=(S.FULL_WIDTH, 3.3), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, t in zip(axes.flat, S.TYPES):
        draw(ax, x, {m: d[1][t] for m, d in data.items()}, gate_label=t == S.TYPES[0])
        S.panel_label(ax, S.TYPE_LABEL[t])
    for ax in axes[-1]:
        ax.set_xlabel("training step")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    S.save(fig, "regime_trajectory_by_type.pdf")


if __name__ == "__main__":
    main()

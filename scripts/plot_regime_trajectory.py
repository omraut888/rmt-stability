"""Figures: bulk KS (gate a) relative to its threshold against training step.

Reads results/stage1/summary_trajectory_<size>.json (scripts/regime_trajectory.py);
no weights are read. Each matrix's bulk KS is divided by the (a) threshold of
its shape (h x h for Q, K, V and attention.dense, h x 4h for the MLP types), so
1.0 is the regime gate for every matrix.

  regime_trajectory.pdf          main figure, one panel: one line per model,
                                 the median over all matrices of that model,
                                 with an interquartile band.
  regime_trajectory_by_type.pdf  appendix, one panel per matrix type: the same
                                 lines and bands, over the layers of that type.

Step 0 cannot sit on a log axis, so it is drawn at x = 10^2 and labelled 0,
with a break mark on the x-axis. Both axes are log scale.

Paper figure rules: vector PDF, no title. The models use three shades of one
dark blue-grey (teal, violet and amber carry other meanings in the paper),
with distinct markers so identity is not carried by shade alone.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pythia import TYPES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "results" / "stage1"
OUT_DIR = ROOT / "paper" / "figures"

MODELS = ["70m", "160m", "410m"]
# light to dark with model size
STYLE = {
    "70m": dict(color="#8a9bb0", marker="^"),
    "160m": dict(color="#4f6379", marker="s"),
    "410m": dict(color="#1c2a3a", marker="o"),
}
STEP0_X = 100


def xpos(rev):
    step = int(rev.removeprefix("step"))
    return STEP0_X if step == 0 else step


def load(model):
    """(revisions, {type: array layers x revisions of bulk KS / threshold})."""
    with open(IN_DIR / f"summary_trajectory_{model}.json") as f:
        d = json.load(f)
    revs, ths = d["settings"]["revisions"], d["settings"]["thresholds"]
    square = {shape.split("x")[0] == shape.split("x")[1]: th["ks_q99"] for shape, th in ths.items()}
    ratios = {}
    for t in TYPES:
        thr = square[not t.startswith("mlp")]
        ratios[t] = np.array([d["summary"][t][r]["bulk_ks"]["per_layer"] for r in revs]).T / thr
    return revs, ratios


def draw(ax, x, data_by_model, gate_label=True):
    for model, v in data_by_model.items():
        q1, med, q3 = np.percentile(v, [25, 50, 75], axis=0)
        st = STYLE[model]
        ax.fill_between(x, q1, q3, color=st["color"], alpha=0.18, lw=0)
        ax.plot(x, med, lw=1.2, ms=3.5, label=f"Pythia-{model.upper()}", **st)
    ax.axhline(1.0, color="black", lw=0.7, ls="--")
    if gate_label:
        ax.annotate("regime gate", (1.0, 1.0), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([STEP0_X, 1e3, 1e4, 1e5])
    ax.set_xticklabels(["0", "$10^3$", "$10^4$", "$10^5$"])
    ax.minorticks_off()
    # break mark on the x-axis between step 0 and step 1000
    tr = ax.get_xaxis_transform()
    for x0 in (260, 340):
        ax.plot([x0 / 1.15, x0 * 1.15], [-0.025, 0.025], transform=tr, color="black", lw=0.7, clip_on=False)


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    data = {m: load(m) for m in MODELS}
    revs = data[MODELS[0]][0]
    assert all(d[0] == revs for d in data.values()), "models have different revisions"
    x = [xpos(r) for r in revs]
    ylabel = "bulk KS / threshold"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
    draw(ax, x, {m: np.vstack([d[1][t] for t in TYPES]) for m, d in data.items()})
    ax.set_xlabel("training step")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    out = OUT_DIR / "regime_trajectory.pdf"
    fig.savefig(out)
    print(f"figure written to {out}")

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, t in zip(axes.flat, TYPES):
        draw(ax, x, {m: d[1][t] for m, d in data.items()}, gate_label=t == TYPES[0])
        ax.text(0.03, 0.97, t, transform=ax.transAxes, va="top", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("training step")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=7)
    out = OUT_DIR / "regime_trajectory_by_type.pdf"
    fig.savefig(out)
    print(f"figure written to {out}")


if __name__ == "__main__":
    main()

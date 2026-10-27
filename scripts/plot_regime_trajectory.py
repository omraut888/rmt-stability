"""Figure: median bulk KS (gate a) against training step, one panel per model.

Reads results/stage1/summary_trajectory_<size>.json (scripts/regime_trajectory.py);
no weights are read. One line per matrix type, median over layers. Dashed lines
are the (a) thresholds for the model's two shapes (h x h and h x 4h).

Step 0 cannot sit on a log axis, so it is drawn at x = 10^2 and labelled 0,
with a break mark on the x-axis. The y-axis is log scale.

Paper figure rules: vector PDF, grey/teal/violet/amber palette, no title.
Output: paper/figures/regime_trajectory.pdf.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "results" / "stage1"
OUT = ROOT / "paper" / "figures" / "regime_trajectory.pdf"

MODELS = ["70m", "160m", "410m"]
GREY, TEAL, VIOLET, AMBER = "#6b7280", "#0d9488", "#7c3aed", "#d97706"
# four colours, six types: attention types solid with circles, MLP types dash-dot with squares
STYLE = {
    "Q": dict(color=TEAL, ls="-", marker="o"),
    "K": dict(color=VIOLET, ls="-", marker="o"),
    "V": dict(color=AMBER, ls="-", marker="o"),
    "attention.dense": dict(color=GREY, ls="-", marker="o"),
    "mlp.dense_h_to_4h": dict(color=TEAL, ls="-.", marker="s"),
    "mlp.dense_4h_to_h": dict(color=VIOLET, ls="-.", marker="s"),
}
STEP0_X = 100


def xpos(rev):
    step = int(rev.removeprefix("step"))
    return STEP0_X if step == 0 else step


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7.0, 2.4), sharey=True, constrained_layout=True)
    for ax, model in zip(axes, MODELS):
        with open(IN_DIR / f"summary_trajectory_{model}.json") as f:
            d = json.load(f)
        revs = d["settings"]["revisions"]
        x = [xpos(r) for r in revs]
        for t, style in STYLE.items():
            y = [d["summary"][t][r]["bulk_ks"]["median"] for r in revs]
            ax.plot(x, y, lw=1.1, ms=3, label=t, **style)
        ths = d["settings"]["thresholds"]
        top = max(th["ks_q99"] for th in ths.values())
        for shape, th in ths.items():
            m, n = (int(v) for v in shape.split("x"))
            ax.axhline(th["ks_q99"], color="black", lw=0.7, ls="--")
            # higher threshold labelled above its line, lower one below
            ax.annotate("h×h" if m == n else "h×4h", (1.0, th["ks_q99"]), xycoords=("axes fraction", "data"),
                        xytext=(2, 2 if th["ks_q99"] == top else -8), textcoords="offset points", fontsize=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([STEP0_X, 1e3, 1e4, 1e5])
        ax.set_xticklabels(["0", "$10^3$", "$10^4$", "$10^5$"])
        ax.minorticks_off()
        # break mark on the x-axis between step 0 and step 1000
        tr = ax.get_xaxis_transform()
        for x0 in (260, 340):
            ax.plot([x0 / 1.15, x0 * 1.15], [-0.025, 0.025], transform=tr, color="black", lw=0.7, clip_on=False)
        ax.set_xlabel("training step")
        ax.text(0.03, 0.97, f"Pythia-{model.upper()}", transform=ax.transAxes, va="top", fontsize=8)
    axes[0].set_ylabel("median bulk KS")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", frameon=False, fontsize=7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"figure written to {OUT}")


if __name__ == "__main__":
    main()

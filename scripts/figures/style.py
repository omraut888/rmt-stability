"""Shared style for the paper figures.

Every figure script in scripts/figures/ imports this module and writes one vector
PDF (plus, for some, an appendix per-type variant) to paper/figures/. Figures read
only committed results JSONs; no weights are loaded.

Paper figure rules (PAPER_PLAN.md):
  - vector PDF only, fonts embedded as TrueType (pdf.fonttype 42);
  - no titles inside plots; the caption carries the finding;
  - one colour language across the paper:
        grey   noise / bulk / init
        teal   signal / learned structure
        violet null distribution / matched-noise baseline
        amber  trap / failure case
    These four hues never encode model size or matrix type. Pythia sizes (70M to 12B)
    use seven shades of one dark blue-grey, light to dark by size, each with its own
    marker, so identity is never carried by shade alone; a size has the same shade and
    marker in every figure. Per-type views are small
    multiples (one panel per matrix type), not six colours.

The four semantic hues were checked with the dataviz palette validator (all-pairs
CVD separation >= 10.6 OKLab dE, normal-vision floor >= 17.2). Grey fails the
validator's chroma floor by design; amber and grey sit near 3:1 contrast on white,
so every series they colour also carries a marker, a line style or a label.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"

# semantic hues
GREY = "#b3b3b3"
GREY_DARK = "#6e6e6e"  # for thin reference lines and text-adjacent marks
TEAL = "#0f7a6c"
VIOLET = "#7b4fa8"
VIOLET_LIGHT = "#b9a0d4"
AMBER = "#c27f00"
INK = "#1a1a1a"

# Pythia sizes, 70M to 12B: one dark blue-grey over seven shades, light to dark by size, each
# size with its own marker. Every figure uses these, so a size has one shade and one marker
# across the paper. MODELS / MODEL_STYLE are the three Stage 1 sizes (seed and H5 figures);
# ALL_MODELS / ALL_STYLE span the A9 extension too. 2.8B is listed in labels for the outcome
# figure only: it is not counted (A9.3, A9.10.3) and has no counted records.
STAGE1_MODELS = ["70m", "160m", "410m"]
EXT_MODELS = ["1b", "1.4b", "6.9b", "12b"]
ALL_MODELS = STAGE1_MODELS + EXT_MODELS
ALL_STYLE = {
    "70m": dict(color="#8a9bb0", marker="^"),
    "160m": dict(color="#707f92", marker="s"),
    "410m": dict(color="#5a697a", marker="o"),
    "1b": dict(color="#475464", marker="v"),
    "1.4b": dict(color="#34404f", marker="p"),
    "6.9b": dict(color="#222d3b", marker="h"),
    "12b": dict(color="#111b27", marker="X"),
}
MODELS = STAGE1_MODELS
MODEL_STYLE = {m: ALL_STYLE[m] for m in MODELS}
MODEL_LABEL = {"70m": "Pythia-70M", "160m": "Pythia-160M", "410m": "Pythia-410M"}
OLMO_STYLE = dict(color="#1c2a3a", marker="D")

ALL_LABEL = {"70m": "70M", "160m": "160M", "410m": "410M", "1b": "1B", "1.4b": "1.4B",
             "2.8b": "2.8B", "6.9b": "6.9B", "12b": "12B"}
# nominal sizes from the model names, for a log parameter axis
NOMINAL_PARAMS = {"70m": 70e6, "160m": 160e6, "410m": 410e6, "1b": 1.0e9, "1.4b": 1.4e9,
                  "2.8b": 2.8e9, "6.9b": 6.9e9, "12b": 12e9}
EXT_REVS = ["step0", "step128", "step256", "step512", "step1000", "step8000", "step36000",
            "step72000", "step143000"]


def ext_record(model, rev):
    """A committed extension record, results/extension/ext_<model>_<rev>.json."""
    return load(f"extension/ext_{model}_{rev}.json")


def stage1_ratios(model, rev, stat="bulk_ks", q="ks_q99"):
    """{type: per-layer stat / its shape's threshold} for a Stage 1 model (summary_trajectory)."""
    d = load(f"stage1/summary_trajectory_{model}.json")
    by_sq = {s.split("x")[0] == s.split("x")[1]: th for s, th in d["settings"]["thresholds"].items()}
    return {t: [v / by_sq[not t.startswith("mlp")][q] for v in d["summary"][t][rev][stat]["per_layer"]]
            for t in TYPES}

TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
TYPE_LABEL = {
    "Q": "Q", "K": "K", "V": "V",
    "attention.dense": "attn. output",
    "mlp.dense_h_to_4h": "MLP up",
    "mlp.dense_4h_to_h": "MLP down",
}

# NeurIPS text width is 5.5 in; a single column figure is about half of it
FULL_WIDTH = 5.5
HALF_WIDTH = 2.7

# step 0 cannot sit on a log axis; draw it at this x and label it 0
STEP0_X = 100


def setup():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def load(relpath):
    """Load a results JSON by its path relative to results/."""
    with open(RESULTS / relpath) as f:
        return json.load(f)


def step_x(rev):
    """x position of a Pythia revision name ('step1000') on the log step axis."""
    step = int(rev.removeprefix("step").split("-")[0])
    return STEP0_X if step == 0 else step


def step_axis(ax, ticks=(1e3, 1e4, 1e5), labels=("$10^3$", "$10^4$", "$10^5$"), step0_x=STEP0_X):
    """Log step axis with step 0 drawn at step0_x, labelled 0, and a break mark."""
    ax.set_xscale("log")
    ax.set_xticks([step0_x, *ticks])
    ax.set_xticklabels(["0", *labels])
    ax.minorticks_off()
    tr = ax.get_xaxis_transform()
    lo, hi = step0_x * 2.6, step0_x * 3.4
    for x0 in (lo, hi):
        ax.plot([x0 / 1.15, x0 * 1.15], [-0.025, 0.025], transform=tr, color=INK, lw=0.6, clip_on=False)


def gate_line(ax, y=1.0, label="bulk-fit threshold", horizontal=True):
    if horizontal:
        ax.axhline(y, color=INK, lw=0.6, ls="--", zorder=1)
        if label:
            ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                        textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK)
    else:
        ax.axvline(y, color=INK, lw=0.6, ls="--", zorder=1)


def panel_label(ax, text, x=0.02, y=0.98, ha="left", va="top"):
    """Small-multiple label (matrix type, model) in the panel corner; not a title."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7.5, color=INK)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out)
    plt.close(fig)
    print(f"figure written to {out.relative_to(ROOT)}")
    return out

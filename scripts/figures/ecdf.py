"""Figures: signed ECDF - MP curves of trained matrices (A11.2) and of detected-rank-matched controls (A17).

Reads
  results/extension/a11_ecdf_{160m,1b,12b}.json        trained representative matrices (A11.2)
  results/extension/a17_curves.json                    A17 controls: full curves of the representative
                                                       (median bulk KS) confirmation replicate of each
                                                       matched cell, and the A17 band of each trained
                                                       representative (scripts/a17_curves.py)
No weights are read. band_for and cell_index are kept for the A15 tables (ecdf_peaks_table.py).

  ecdf_trained_vs_control.pdf       (Results 4.2) rows Pythia-160M, 1B, 12B (shapes 768, 2048, 5120); one
                                    panel per matrix type. The bulk ECDF - MP at sigma_hat of the trained
                                    representative matrix at step143000 (ink), against the representative S1 and
                                    S2 A17 controls (violet, solid and dashed) of the same shape and of the A17
                                    band of the trained matrix. A band with an unmatched cell (768x768 p90 S1)
                                    is marked "not counted" and shows the matched family only.
  ecdf_trained_vs_control_best.pdf  the same at each matrix's best-case sigma (appendix).
  ecdf_trained_onset.pdf            trained only: step0, first failing checkpoint and step143000 at sigma_hat
                                    (appendix). Needs no control records.

The x axis is lambda / lambda_plus. The captions must state the A17 outcomes (sigma_hat A, best-case C; A19).

Usage: python ecdf.py [--onset-only]   (without a17_curves.json, only ecdf_trained_onset.pdf can be built)
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

import style as S

MODELS = ["160m", "1b", "12b"]
MODEL_LABEL = {"160m": "Pythia-160M", "1b": "Pythia-1B", "12b": "Pythia-12B"}
SHAPES = ["768x768", "768x3072", "2048x2048", "2048x8192", "5120x5120", "5120x20480"]
LEVELS = ["p10", "p50", "p90"]
FAMILIES = ["S1", "S2"]


def cell_index(shape, level, family):
    return (SHAPES.index(shape) * len(LEVELS) + LEVELS.index(level)) * len(FAMILIES) + FAMILIES.index(family)


def band_for(rm, bands):
    """The r/m band (p10, p50, p90) whose trained range contains rm; the nearest band if none does."""
    for lv in LEVELS:
        lo, hi = bands[lv]["rm_range"]
        if lo <= rm <= hi:
            return lv
    return min(LEVELS, key=lambda lv: min(abs(rm - bands[lv]["rm_range"][0]), abs(rm - bands[lv]["rm_range"][1])))


def trained(model, load=S.load):
    """{type: (key, shape, first_failure, curves by revision)} from the committed A11.2 record."""
    d = load(f"extension/a11_ecdf_{model}.json")["matrices"]
    return {v["type"]: (k, v["shape"], v["first_failure"], v["curves"]) for k, v in d.items()}


def a17_curves(load=S.load):
    try:
        return load("extension/a17_curves.json")
    except FileNotFoundError:
        return None


def pairs(scale, load=S.load):
    """[(model, type, trained curve at step143000, band, {family: A17 control curve or None if unmatched})]."""
    rec = a17_curves(load)
    if rec is None:
        raise SystemExit("results/extension/a17_curves.json missing: run scripts/a17_curves.py, or use --onset-only")
    out = []
    for model in MODELS:
        for t, (key, shape, _, curves) in trained(model, load).items():
            lv = rec["figure_bands"][f"{model}/step143000/{key}"]["band"]
            cc = {}
            for f in FAMILIES:
                c = rec["cells"][str(cell_index(shape, lv, f))]
                cc[f] = c["curves"][scale] if c["status"] == "matched" else None
            out.append((model, t, curves["step143000"][scale], lv, cc))
    return out


def draw(ax, c, **kw):
    x = np.asarray(c["x"]) / c["lambda_plus"]
    ax.plot(x, c["bulk"], **kw)


def grid():
    fig, axes = plt.subplots(len(MODELS), len(S.TYPES), figsize=(S.FULL_WIDTH, 3.6), sharex=True, sharey="row",
                             constrained_layout=True)
    for ax in axes.flat:
        ax.axhline(0, color=S.GREY_DARK, lw=0.5, zorder=1)
        ax.axvline(1, color=S.GREY, lw=0.5, ls=":", zorder=1)
        ax.set_xlim(0, 1.15)
        ax.tick_params(labelsize=6)
    for j, t in enumerate(S.TYPES):
        axes[0, j].set_title(S.TYPE_LABEL[t], fontsize=7)
    for i, m in enumerate(MODELS):
        axes[i, 0].set_ylabel(f"{MODEL_LABEL[m]}\nECDF $-$ MP", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\lambda/\lambda_+$", fontsize=7)
    return fig, axes


def trained_vs_control(scale, name, load=S.load):
    rows = pairs(scale, load)
    fig, axes = grid()
    style = {"S1": dict(color=S.VIOLET, lw=0.9, label="spread-strength control"),
             "S2": dict(color=S.VIOLET, lw=0.9, ls="--", label="resampled-strength control")}
    for m, t, c, lv, cc in rows:
        ax = axes[MODELS.index(m), S.TYPES.index(t)]
        for f in FAMILIES:
            if cc[f] is not None:
                draw(ax, cc[f], zorder=2, **style[f])
        draw(ax, c, color=S.INK, lw=1.1, label="trained, step 143000", zorder=3)
        unmatched = [f for f in FAMILIES if cc[f] is None]
        if unmatched:  # upper right, clear of the curves
            only = "/".join({"S1": "spread-strength", "S2": "resampled-strength"}[f] for f in FAMILIES if cc[f] is not None)
            ax.annotate(f"{lv}\nnot counted\n({only} only)", (0.97, 0.95), xycoords="axes fraction", ha="right",
                        va="top", fontsize=5.5, color=S.GREY_DARK)
        else:
            ax.annotate(lv, (0.97, 0.05), xycoords="axes fraction", ha="right", fontsize=5.5, color=S.GREY_DARK)
    h, lab = [], []
    for ax in axes.flat:  # one legend entry per label, from whichever panels carry it
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh), lab.append(ll)
    order = [lab.index(x) for x in ("spread-strength control", "resampled-strength control", "trained, step 143000")]
    h, lab = [h[i] for i in order], [lab[i] for i in order]
    fig.legend(h, lab, loc="outside upper center", ncol=3, fontsize=6.5)
    S.save(fig, name)


def onset(load=S.load):
    fig, axes = grid()
    shade = {"step0": dict(color=S.GREY, lw=0.8), "first": dict(color=S.GREY_DARK, lw=0.9, ls="--"),
             "step143000": dict(color=S.INK, lw=1.1)}
    for m in MODELS:
        for t, (_, _, first, curves) in trained(m, load).items():
            ax = axes[MODELS.index(m), S.TYPES.index(t)]
            draw(ax, curves["step0"]["sigma_hat"], label="step 0", zorder=2, **shade["step0"])
            draw(ax, curves[first]["sigma_hat"], label="first failing checkpoint", zorder=2, **shade["first"])
            draw(ax, curves["step143000"]["sigma_hat"], label="step 143000", zorder=3, **shade["step143000"])
            ax.annotate(first.replace("step", "step "), (0.97, 0.05), xycoords="axes fraction", ha="right",
                        fontsize=5.5, color=S.GREY_DARK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, fontsize=6.5)
    S.save(fig, "ecdf_trained_onset.pdf")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--onset-only", action="store_true")
    a = p.parse_args(argv)
    S.setup()
    onset()
    if not a.onset_only:
        trained_vs_control("sigma_hat", "ecdf_trained_vs_control.pdf")
        trained_vs_control("best_case", "ecdf_trained_vs_control_best.pdf")


if __name__ == "__main__":
    main()

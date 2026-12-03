"""Figure: the gate (a) failure replicates across training seeds and in OLMo.

Reads
  results/stage1/summary_trajectory_<size>.json          seed 0 (standard Pythia; A2.3 (ii))
  results/exploratory/summary_polypythia_excl_restarts.json  seeds 1-9, version 2 of A6.2
  results/exploratory/summary_polypythia.json            version 1, only for the two
                                                         post-restart checkpoints
  results/exploratory/summary_olmo.json                  OLMo-1B-0724 (A4.6 (iii))
No weights are read.

  replication.pdf  (a-c) fraction of matrices passing the bulk-fit test against training step, one
                   line per seed. Seed 0 is the thick line. 410M seeds 3 and 4 end at
                   step72000 because their step143000 comes after a restart from their own
                   step-0 weights (A6.1); those two checkpoints are drawn as amber crosses
                   and are not part of the replication (A6.2).
                   (d) OLMo-1B: bulk KS / threshold for each of the 112 matrices at step0,
                   step727000 and step1454000, with the median. `main` has the same
                   statistics as step1454000 (A6.3) and is not drawn separately.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

SEED_REVS = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]
OLMO_REVS = ["step0-tokens0B", "step727000-tokens1524B", "step1454000-tokens3048B"]
OLMO_SQUARE = {"q", "k", "v", "o"}


def seed_fractions(summary, model):
    """{seed: [(rev, fraction passing (a))]} over all matrix types of one size."""
    s = summary[model]
    seeds = sorted({sd for t in s for r in s[t] for sd in s[t][r]["per_seed"]}, key=lambda z: int(z[4:]))
    out = {}
    for sd in seeds:
        pts = []
        for r in SEED_REVS:
            recs = [s[t][r]["per_seed"].get(sd) for t in S.TYPES]
            if all(recs):
                pts.append((r, sum(x["pass_a"] for x in recs) / sum(x["n_layers"] for x in recs)))
        out[sd] = pts
    return out


def seed0_fraction(model):
    d = S.load(f"stage1/summary_trajectory_{model}.json")
    n = len(d["settings"]["layers"]) * len(S.TYPES)
    return [(r, sum(d["summary"][t][r]["pass_a"] for t in S.TYPES) / n) for r in SEED_REVS]


def main():
    S.setup()
    v2 = S.load("exploratory/summary_polypythia_excl_restarts.json")
    v1 = S.load("exploratory/summary_polypythia.json")["summary"]
    excluded = v2["excluded"]

    fig, axes = plt.subplots(1, 4, figsize=(S.FULL_WIDTH, 1.9), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    for ax, m, letter in zip(axes[:3], S.MODELS, "abc"):
        st = S.MODEL_STYLE[m]
        for sd, pts in seed_fractions(v2["summary"], m).items():
            ax.plot([S.step_x(r) for r, _ in pts], [f for _, f in pts], color=st["color"], lw=0.6,
                    alpha=0.8, zorder=2, label="seeds 1–9" if sd == "seed1" else None)
        pts = seed0_fraction(m)
        ax.plot([S.step_x(r) for r, _ in pts], [f for _, f in pts], color=st["color"], lw=1.6,
                marker=st["marker"], zorder=3, label="seed 0")
        for key in excluded:
            size, sd, rev = key.split("/")
            if size != m:
                continue
            recs = [v1[m][t][rev]["per_seed"][sd] for t in S.TYPES]
            frac = sum(x["pass_a"] for x in recs) / sum(x["n_layers"] for x in recs)
            ax.plot([S.step_x(rev)], [frac], ls="none", marker="x", ms=4, mew=1.0, color=S.AMBER,
                    zorder=4, label="post-restart" if sd == "seed3" else None)
        S.step_axis(ax)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("training step")
        S.panel_label(ax, f"({letter}) {S.MODEL_LABEL[m].removeprefix('Pythia-')}", x=0.98, y=0.98, ha="right")
        if m != S.MODELS[0]:
            ax.set_yticklabels([])
    axes[0].set_ylabel("fraction passing the bulk-fit test")
    axes[2].legend(loc="center right", bbox_to_anchor=(1.0, 0.62), handlelength=1.2, borderaxespad=0.1)

    o = S.load("exploratory/summary_olmo.json")
    ths = o["thresholds"]
    summ = o["summary"]
    for t in summ:
        assert summ[t]["main"]["bulk_ks"]["per_layer"] == summ[t][OLMO_REVS[2]]["bulk_ks"]["per_layer"], \
            f"OLMo main differs from step1454000 for {t}; A6.3 no longer holds"
    ax = axes[3]
    rng = np.random.default_rng(0)
    meds = []
    for i, r in enumerate(OLMO_REVS):
        vals = []
        for t in summ:
            th = ths["2048x2048" if t in OLMO_SQUARE else "2048x8192"]["ks_q99"]
            vals += [v / th for v in summ[t][r]["bulk_ks"]["per_layer"]]
        vals = np.array(vals)
        colour = S.GREY if i == 0 else S.OLMO_STYLE["color"]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=4, marker=S.OLMO_STYLE["marker"],
                   facecolor="none", edgecolor=colour, lw=0.5, zorder=2)
        meds.append(np.median(vals))
    ax.plot(range(len(OLMO_REVS)), meds, color=S.INK, lw=1.0, zorder=3)
    S.gate_line(ax, label=None)
    ax.set_yscale("log")
    ax.set_xticks(range(len(OLMO_REVS)))
    ax.set_xticklabels(["0", "727k", "1454k"])
    ax.set_xlim(-0.5, len(OLMO_REVS) - 0.5)
    ax.set_xlabel("training step")
    ax.set_ylabel("bulk KS / threshold")
    S.panel_label(ax, "(d) OLMo-1B", x=0.98, y=0.03, ha="right", va="bottom")
    S.save(fig, "replication.pdf")


if __name__ == "__main__":
    main()

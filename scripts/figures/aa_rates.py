"""Figure: the A/A diagnostic shows the per-unit window bootstrap is anticonservative.

Reads results/h5/aa_diagnostic.json (scripts/h5_aa_diagnostic.py; A5.3). No weights
are read.

  aa_rates.pdf  for each model and checkpoint: the unadjusted fraction of units with
                p <= 0.01 when two draws of the same intervention are compared (an A/A
                test, every unit null). Small grey points are the 18 families
                (3 interventions x 6 ordered draw pairs); the amber diamond is the pooled
                fraction. The dotted line is the nominal 0.01 and the dashed line the
                A5.3 rule, 0.05 (five times nominal).
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

SCOPES = ["70m/step0", "70m/step143000", "160m/step0", "160m/step143000"]


def label(scope):
    m, rev = scope.split("/")
    return f"{m.upper()}\nstep {rev.removeprefix('step')}"


def main():
    S.setup()
    d = S.load("h5/aa_diagnostic.json")
    nominal, rule = d["alpha"], d["rule"]
    res = d["results"]

    fig, ax = plt.subplots(figsize=(S.HALF_WIDTH, 2.0), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, sc in enumerate(SCOPES):
        r = res[sc]
        assert r["status"] == "complete", f"{sc} is {r['status']}"
        fam = np.array([f["frac_p01"] for f in r["families"].values()])
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(fam)), fam, s=6, color=S.GREY, lw=0, zorder=2,
                   label="family (intervention, draw pair)" if i == 0 else None)
        ax.plot([i], [r["pooled"]["frac_p01"]], ls="none", marker="D", ms=5, mfc=S.AMBER, mec="white",
                mew=0.5, zorder=3, label="pooled" if i == 0 else None)
    ax.axhline(nominal, color=S.GREY_DARK, lw=0.6, ls=":", zorder=1)
    ax.axhline(rule, color=S.INK, lw=0.6, ls="--", zorder=1)
    ax.annotate("rule 0.05", (1.0, rule), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                textcoords="offset points", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(SCOPES)))
    ax.set_xticklabels([label(s) for s in SCOPES], fontsize=6.5)
    ax.set_xlim(-0.5, len(SCOPES) - 0.5)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel(r"A/A fraction with $p \leq 0.01$")
    ax.legend(loc="upper center", ncol=2, handletextpad=0.2, columnspacing=0.8)
    S.save(fig, "aa_rates.pdf")


if __name__ == "__main__":
    main()

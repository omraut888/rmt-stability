"""Full ECDF - MP curves of one representative A17 confirmation replicate per matched cell, for the figures.

The A17 records (a17_control_cell<ii>.json) keep curve summaries only. For each matched cell this
re-simulates the replicate with the median bulk KS of its 100 confirmation replicates (the upper median,
as A11.2 and A15 choose their representatives) from its recorded seed, SeedSequence([17, 1, cell, rep]).
It checks the result against the record (r_tw99 exactly; bulk KS and best-case sigma ratio to a relative
1e-6, the A15.1 tolerance; the sigma_hat and best-case curve summaries to 1e-9), and stores the full curves
at sigma_hat and at the best-case scale. It also records the A17 band (a17.band_members) of each A11.2
representative trained matrix shown in the figures. It computes no new statistic and changes no record.

Writes results/extension/a17_curves.json (refuses to overwrite). Exits non-zero on any mismatch.
Usage: python a17_curves.py
"""
import json
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import a11
import a17
import outputs

OUT = a11.ROOT / "results" / "extension"
RTOL = 1e-6
CURVE_TOL = 1e-9


def representative_rep(replicates):
    return sorted(replicates, key=lambda d: d["bulk_ks"])[len(replicates) // 2]["rep"]


def figure_bands():
    """{model/step143000/key: band} for the A11.2 representatives of 160M, 1B and 12B."""
    out = {}
    for model in ("160m", "1b", "12b"):
        d = json.loads((OUT / f"a11_ecdf_{model}.json").read_text())["matrices"]
        for k, v in d.items():
            key = f"{model}/step143000/{k}"
            bands = a17.band_members(v["shape"])
            out[key] = dict(shape=v["shape"], band=[lv for lv, ks in bands.items() if key in ks][0])
    return out


def main():
    name = "a17_curves.json"
    outputs.refuse_existing(OUT, [name])
    t0 = time.time()
    res = dict(purpose="figure curves of A17 representative confirmation replicates (scripts/a17_curves.py)",
               code_commit=a11._commit(), host=socket.gethostname(), cells={}, figure_bands=figure_bands(),
               mismatches=[])
    for i in range(36):
        rec = json.loads((OUT / f"a17_control_cell{i:02d}.json").read_text())
        if rec["status"] != "matched":
            res["cells"][str(i)] = dict(cell=rec["cell"], status=rec["status"])
            continue
        c, m, n, xh, th = a17.cell_setup(i)
        rep = representative_rep(rec["replicates"])
        row = [r for r in rec["replicates"] if r["rep"] == rep][0]
        r, s = a17.simulate(c["family"], rec["rank"], m, n, xh, th, a17.conf_seed(i, rep))
        curves = dict(sigma_hat=a11.ecdf_curves(s, m, n, 1.0), best_case=a11.ecdf_curves(s, m, n, r["sigma_ratio"]))
        bad = []
        if r["r_tw99"] != row["r_tw99"]:
            bad.append("r_tw99")
        for k in ("bulk_ks", "sigma_ratio"):
            if abs(r[k] - row[k]) > RTOL * abs(row[k]):
                bad.append(k)
        for sc, cv in curves.items():
            summ = a11.curve_summary(cv)
            for k in ("max_pos", "max_pos_at", "max_neg", "max_neg_at", "excluded_fraction"):
                if abs(summ[k] - row["curves"][sc][k]) > CURVE_TOL:
                    bad.append(f"{sc}.{k}")
        if bad:
            res["mismatches"].append(dict(cell=i, rep=rep, fields=bad))
        res["cells"][str(i)] = dict(cell=rec["cell"], status="matched", rank=rec["rank"], rep=rep,
                                    seed=f"SeedSequence([17, 1, {i}, {rep}])", bulk_ks=r["bulk_ks"],
                                    r_tw99=r["r_tw99"], identity_ok=not bad, curves=curves)
        print(f"cell {i:02d} {c['shape']} {c['level']} {c['family']} rep {rep} | "
              f"{'ok' if not bad else 'MISMATCH ' + ','.join(bad)}", flush=True)
    res["finished"] = datetime.now().isoformat(timespec="seconds")
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / name).write_text(json.dumps(res))
    print(f"wrote {OUT / name}; {len(res['mismatches'])} mismatches")
    return 1 if res["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())

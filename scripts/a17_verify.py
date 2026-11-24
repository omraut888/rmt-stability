"""Independent check of the A17 records and recomputation of the A17.6 outcome.

Reads only JSON records (committed extension and Stage-1 records, and the A17 records). Imports nothing
from scripts/a17.py or scripts/a11.py: the targets, bands, tuning decisions, confirmation status,
trained-side membership and the A17.6 outcome are rebuilt here from the amendment text and compared
with what a17.py wrote. Writes results/extension/a17_verify.json (refuses to overwrite) and exits
non-zero if any check fails.

Also reports, per band and scale, descriptive quantities that are not part of the A17.6 rule: the fraction
of trained matrices below the control 5th percentile, and each family's control minimum, 5th percentile,
median and count of peaks at lambda = 0, with the family that supplies the pooled minimum.
Usage: a17_verify.py [--print] [--out PATH].
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "extension"
STAGE1 = ROOT / "results" / "stage1"

SHAPES = ["768x768", "768x3072", "2048x2048", "2048x8192", "5120x5120", "5120x20480"]
LEVELS = ["p10", "p50", "p90"]
FAMILIES = ["S1", "S2"]
SOURCE = {"768x768": ["160m"], "768x3072": ["160m"], "2048x2048": ["1b", "1.4b"],
          "2048x8192": ["1b", "1.4b"], "5120x5120": ["12b"], "5120x20480": ["12b"]}
REVS = ["step72000", "step143000"]
# A17.2 table, typed in from PREREGISTRATION.md.
A17_TARGETS = {"768x768": (0.0853, 0.1302, 0.1895), "768x3072": (0.0677, 0.1048, 0.1257),
               "2048x2048": (0.0684, 0.1016, 0.1243), "2048x8192": (0.0559, 0.1089, 0.1289),
               "5120x5120": (0.0759, 0.1037, 0.1315), "5120x20480": (0.0973, 0.1221, 0.1459)}
GRID = [1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00, 3.50]
EXT_GRID = [4.00, 5.00]
TOL, CAP = 0.10, 0.75
SCALES = ["sigma_hat", "best_case"]

problems, notes = [], []


def check(cond, msg):
    if not cond:
        problems.append(msg)


def load(p):
    return json.loads(Path(p).read_text())


def dims(shape):
    return tuple(map(int, shape.split("x")))


# ---------- trained matrices from the committed records ----------

def trained(shape):
    """[(r/m, pass_a, best_ks / threshold, pass_a_best, sigma_ratio, key)] for the A17.2 matrices of a shape.

    The tuple order is the one a11_control_summary.json sorts on, so ties in r/m at a tertile boundary are
    broken the same way (A17.2: the bands are those of that record)."""
    m, n = dims(shape)
    out = []
    for model in SOURCE[shape]:
        for rev in REVS:
            if model == "160m":
                tr = load(STAGE1 / "summary_trajectory_160m.json")["summary"]
                bf = load(STAGE1 / "summary_best_mp_fit.json")["models"]["160m"]["matrices"]
                for t, v in tr.items():
                    if (m == n) != (not t.startswith("mlp")):
                        continue
                    for i, r in enumerate(v[rev]["r_tw99"]["per_layer"]):
                        b = bf[f"{rev}/{t}/{i}"]
                        check(b["shape"] == shape, f"160m {rev}/{t}/{i} shape {b['shape']}")
                        out.append((r / m, b["pass_a"], b["best_ks"] / b["ks_threshold"], b["pass_a_best"],
                                    b["sigma_ratio"], f"160m/{rev}/{t}/{i}"))
            else:
                for k, c in load(EXT / f"ext_{model}_{rev}.json")["matrices"].items():
                    if c["shape"] == shape:
                        out.append((c["r_tw99"] / m, c["pass_a"], c["best_ks"] / c["ks_threshold"],
                                    c["pass_a_best"], c["sigma_ratio"], f"{model}/{rev}/{k}"))
    return out


def tertiles(n):
    """np.array_split sizes: the first n % 3 groups get one extra."""
    q, r = divmod(n, 3)
    sizes = [q + (i < r) for i in range(3)]
    return [range(sum(sizes[:i]), sum(sizes[:i + 1])) for i in range(3)]

def band_stats(trained_locs, control_locs):
    """One band at one scale. control_locs: {family: [peak locations]}; the A17.6 comparison pools them.

    Per-family minima, 5th percentiles and medians are descriptive and not part of the A17.6 rule."""
    tl = np.asarray(trained_locs, dtype=float)
    cl = np.concatenate([np.asarray(v, dtype=float) for v in control_locs.values()])
    cmin, p5 = float(cl.min()), float(np.percentile(cl, 5))
    fam = {f: dict(min=float(np.min(v)), p5=float(np.percentile(v, 5)), median=float(np.median(v)),
                   n=len(v), n_at_zero=int(np.sum(np.asarray(v) == 0)))
           for f, v in control_locs.items()}
    return dict(n_trained=len(tl), n_controls=len(cl), trained_median=float(np.median(tl)),
                trained_range=[float(tl.min()), float(tl.max())], control_min=cmin, control_p5=p5,
                control_median=float(np.median(cl)), separated=bool(np.median(tl) < cmin),
                frac_below_control_min=float(np.mean(tl < cmin)), frac_below_control_p5=float(np.mean(tl < p5)),
                control_min_family=min(fam, key=lambda f: (fam[f]["min"], f)), families=fam)


def outcome_of(shapes):
    """A17.6: shapes {shape: {"counted", "separated"}} -> A, B, C or undetermined."""
    cs = [v for v in shapes.values() if v["counted"]]
    nsep = sum(v["separated"] for v in cs)
    out = "undetermined" if len(cs) < 4 else "A" if nsep == len(cs) else "B" if nsep <= 2 else "C"
    return out, len(cs), nsep


def main(argv=None):
    """Run every check; write the record unless --print; return 1 if any check fails."""
    argv = sys.argv[1:] if argv is None else argv
    print_only = "--print" in argv
    out_path = argv[argv.index("--out") + 1] if "--out" in argv else None
    problems.clear()
    notes.clear()
    bands, alt_bands, targets_out = {}, {}, {}
    ctrl_summary = load(EXT / "a11_control_summary.json")["trained"]
    for s in SHAPES:
        raw = trained(s)
        rows = sorted(raw)
        alt = sorted(raw, key=lambda x: x[0])  # sensitivity: ties kept in record order
        bands[s], alt_bands[s] = {}, {}
        targets_out[s] = {}
        for i, (lv, idx) in enumerate(zip(LEVELS, tertiles(len(rows)))):
            members = [rows[j] for j in idx]
            alt_bands[s][lv] = [alt[j] for j in idx]
            t = float(np.median([r[0] for r in members]))
            targets_out[s][lv] = t
            check(round(t, 4) == A17_TARGETS[s][i], f"target {s} {lv}: {t:.6f} vs A17.2 {A17_TARGETS[s][i]}")
            lo, hi = ctrl_summary[s][lv]["rm_range"]
            check(abs(members[0][0] - lo) < 1e-12 and abs(members[-1][0] - hi) < 1e-12 and
                  ctrl_summary[s][lv]["n"] == len(members), f"band {s} {lv} differs from a11_control_summary.json")
            bands[s][lv] = members
        # Ties across a tertile boundary would make membership depend on tie-breaking.
        for a, b in zip(LEVELS, LEVELS[1:]):
            if abs(bands[s][a][-1][0] - bands[s][b][0][0]) < 1e-12:
                notes.append(f"{s}: r/m tie across the {a}/{b} boundary ({bands[s][a][-1][0]:.6f})")

    # ---------- cells: A11.1 order (shape, level, family) ----------

    cells = [(s, lv, f) for s in SHAPES for lv in LEVELS for f in FAMILIES]


    def rank_of(c, t, m):
        return int(min(round(c * t * m), math.floor(CAP * m)))


    def within(d, t):
        return abs(d - t) <= TOL * t


    cell_out = {}
    for i, (s, lv, f) in enumerate(cells):
        m, n = dims(s)
        t = A17_TARGETS[s][LEVELS.index(lv)]
        sw = load(EXT / f"a17_sweep_cell{i:02d}.json")
        cf = load(EXT / f"a17_control_cell{i:02d}.json")
        tag = f"cell {i:02d} {s} {lv} {f}"
        check(sw["cell"] == dict(index=i, shape=s, level=lv, family=f), f"{tag}: sweep cell header {sw['cell']}")
        check(sw["target"] == t, f"{tag}: sweep target {sw['target']}")
        # Replicates by grid point, recomputed.
        by_k = {}
        for r in sw["replicates"]:
            check(r["detected"] == r["r_tw99"] / m, f"{tag}: sweep detected != r_tw99/m")
            by_k.setdefault(r["k"], []).append(r)
        pts = {}
        for k, reps in by_k.items():
            check(sorted(r["rep"] for r in reps) == list(range(20)), f"{tag}: k={k} reps {sorted(r['rep'] for r in reps)}")
            check(len({r["rank"] for r in reps}) == 1, f"{tag}: k={k} mixed ranks")
            pts[k] = (reps[0]["rank"], float(np.median([r["detected"] for r in reps])))
        for k, c in enumerate(GRID):
            check(k in pts and pts[k][0] == rank_of(c, t, m), f"{tag}: grid point k={k} rank")
        extended = all(pts[k][1] < t for k in range(len(GRID)))
        for k, c in enumerate(EXT_GRID, start=9):
            if extended:
                check(k in pts and pts[k][0] == rank_of(c, t, m), f"{tag}: extension k={k} rank")
            else:
                check(k not in pts, f"{tag}: extension point k={k} run without the A17.3 step-5 condition")
        for p in sw["points"]:
            check(abs(pts[p["k"]][1] - p["median_detected"]) < 1e-15 and pts[p["k"]][0] == p["rank"],
                  f"{tag}: recorded point k={p['k']} differs from its replicates")

        # A17.3 steps 3-6 as written: choose among grid points, interpolate once, extend if all below t.
        def decide(keys):
            k = min(keys, key=lambda k: (abs(pts[k][1] - t), k))
            if within(pts[k][1], t):
                return dict(status="matched", rank=pts[k][0], k=k, reason="grid point")
            srt = sorted(keys, key=lambda k: pts[k][0])
            for a, b in zip(srt, srt[1:]):
                (r0, d0), (r1, d1) = pts[a], pts[b]
                if d0 <= t <= d1 and d1 > d0:
                    ri = int(round(r0 + (t - d0) * (r1 - r0) / (d1 - d0)))
                    if 99 not in pts or pts[99][0] != ri:
                        return dict(status="error", reason=f"interpolated rank {ri} not run")
                    return dict(status="matched" if within(pts[99][1], t) else "unmatched",
                                rank=ri if within(pts[99][1], t) else None, k=99, reason="interpolated")
            return dict(status="unmatched", rank=None, k=None, reason="no bracketing pair")

        grid_keys = list(range(len(GRID)))
        first = decide(grid_keys)
        # Text order: step 3 (grid choice) before step 5; the code extends before choosing when all D_k < t.
        text_dec = first if first["status"] == "matched" or not extended else decide(grid_keys + [9, 10])
        code_dec = decide(grid_keys + ([9, 10] if extended else []))
        if text_dec.get("rank") != code_dec.get("rank"):
            problems.append(f"{tag}: text-order and code-order choices differ ({text_dec} vs {code_dec})")
        dec = sw["decision"]
        check(dec["status"] == code_dec["status"] and dec.get("rank") == code_dec.get("rank"),
              f"{tag}: recorded decision {dec} vs recomputed {code_dec}")
        check(99 in pts or code_dec.get("reason") != "interpolated", f"{tag}: interpolation missing")
        check(not (99 in pts and code_dec.get("reason") != "interpolated"), f"{tag}: interpolation run but not used")

        # Confirmation.
        row = dict(shape=s, level=lv, family=f, target=t, extended=extended, sweep_reason=dec["reason"],
                   sweep_status=dec["status"], sweep_rank=dec.get("rank"),
                   sweep_median=dec.get("median_detected"), points={str(k): pts[k] for k in sorted(pts)})
        if dec["status"] != "matched":
            check(cf["status"] == "unmatched" and cf["replicates"] == [], f"{tag}: confirmation run for unmatched cell")
            row.update(status="unmatched", rank=None, median=None)
        else:
            reps = cf["replicates"]
            check([r["rep"] for r in reps] == list(range(100)), f"{tag}: confirmation reps")
            check(cf["rank"] == dec["rank"], f"{tag}: confirmation rank {cf['rank']} vs sweep {dec['rank']}")
            check(all(r["detected"] == r["r_tw99"] / m for r in reps), f"{tag}: confirm detected != r_tw99/m")
            d = np.array([r["detected"] for r in reps])
            med = float(np.median(d))
            status = "matched" if within(med, t) else "unmatched"
            check(abs(med - cf["median_detected"]) < 1e-15 and status == cf["status"], f"{tag}: confirmation status")
            check(cf["seed"] == f"SeedSequence([17, 1, {i}, rep])", f"{tag}: confirm seed {cf['seed']}")
            for r in reps:
                for sc in SCALES + ["true_sigma"]:
                    check(np.isfinite(r["curves"][sc]["max_pos_at"]), f"{tag}: non-finite peak")
            row.update(status=status, rank=cf["rank"], median=med, rel_error=(med - t) / t,
                       p10=float(np.percentile(d, 10)), p90=float(np.percentile(d, 90)),
                       pass_a=int(sum(r["pass_a"] for r in reps)), pass_a_best=int(sum(r["pass_a_best"] for r in reps)),
                       host=cf["host"], code_commit=cf["code_commit"], runtime_s=cf["runtime_s"])
        check(sw["seed"] == f"SeedSequence([17, 0, {i}, k, rep])", f"{tag}: sweep seed {sw['seed']}")
        row["sweep_host"], row["sweep_commit"] = sw.get("host"), sw.get("code_commit")
        cell_out[i] = row

    # ---------- trained side ----------

    tr = {}
    for model in ["160m", "1b", "1.4b", "12b"]:
        rec = load(EXT / f"a17_trained_{model}.json")
        tr.update(rec["matrices"])
    expected = {r[5]: (s, r) for s in SHAPES for lv in LEVELS for r in bands[s][lv]}
    check(len(expected) == 1056, f"{len(expected)} trained matrices in the bands, A17.4 says 1056")
    check(set(tr) == set(expected), f"trained records: {len(set(tr) - set(expected))} extra, "
          f"{len(set(expected) - set(tr))} missing")
    max_ratio_dev = max_exc_dev = 0.0
    for k, (s, r) in expected.items():
        v = tr[k]
        check(v["shape"] == s, f"{k}: shape")
        # sigma_hat curve excludes the TW99 outliers: its excluded fraction is the committed r/m.
        max_exc_dev = max(max_exc_dev, abs(v["curves"]["sigma_hat"]["excluded_fraction"] - r[0]))
        max_ratio_dev = max(max_ratio_dev, abs(v["sigma_ratio"] - r[4]) / r[4])
    check(max_exc_dev < 1e-12, f"trained excluded fraction differs from committed r/m by {max_exc_dev}")
    check(max_ratio_dev < 1e-9, f"trained best-case sigma ratio differs from committed by {max_ratio_dev}")

    # ---------- A17.6 ----------

    CTRL = {i: load(EXT / f"a17_control_cell{i:02d}.json")["replicates"] for i in range(36)}


    def a176(bands):
        scales = {}
        for sc in SCALES:
            shapes = {}
            for s in SHAPES:
                bout = {}
                for lv in LEVELS:
                    idx = [cells.index((s, lv, f)) for f in FAMILIES]
                    if any(cell_out[i]["status"] != "matched" for i in idx):
                        bout[lv] = None
                        continue
                    tl = [tr[r[5]]["curves"][sc]["max_pos_at"] for r in bands[s][lv]]
                    cl = {f: [r["curves"][sc]["max_pos_at"] for r in CTRL[i]] for f, i in zip(FAMILIES, idx)}
                    bout[lv] = band_stats(tl, cl)
                counted = [b for b in bout.values() if b is not None]
                cnt = len(counted) >= 2
                shapes[s] = dict(bands=bout, counted=cnt, n_counted_bands=len(counted),
                                 separated=bool(cnt and all(b["separated"] for b in counted)))
            out, ncs, nsep = outcome_of(shapes)
            scales[sc] = dict(shapes=shapes, n_counted=ncs, n_separated=nsep, outcome=out)
        return scales


    scales = a176(bands)
    alt_scales = a176(alt_bands)
    tie_sensitivity = {sc: dict(outcome=alt_scales[sc]["outcome"],
                                same_separation=all(alt_scales[sc]["shapes"][s]["bands"][lv] is None or
                                                    alt_scales[sc]["shapes"][s]["bands"][lv]["separated"] ==
                                                    scales[sc]["shapes"][s]["bands"][lv]["separated"]
                                                    for s in SHAPES for lv in LEVELS))
                       for sc in SCALES}


    # ---------- compare with a17_summary.json ----------

    summ = load(EXT / "a17_summary.json")
    for sc in SCALES:
        check(summ["scales"][sc]["outcome"] == scales[sc]["outcome"], f"{sc}: outcome {summ['scales'][sc]['outcome']} "
              f"vs recomputed {scales[sc]['outcome']}")
        for s in SHAPES:
            a, b = summ["scales"][sc]["shapes"][s], scales[sc]["shapes"][s]
            check(a["counted"] == b["counted"] and a["separated"] == b["separated"], f"{sc} {s}: shape result")
            for lv in LEVELS:
                x, y = a["bands"][lv], b["bands"][lv]
                if x is None or y is None:
                    check(x is None and y is None, f"{sc} {s} {lv}: counted in one only")
                    continue
                for key in ("n_trained", "n_controls", "trained_median", "control_min", "control_p5",
                            "separated", "frac_below_control_min"):
                    check(x[key] == y[key], f"{sc} {s} {lv} {key}: {x[key]} vs {y[key]}")
    for i in range(36):
        a = summ["cells"][str(i)]
        check(a["status"] == cell_out[i]["status"] and a["rank"] == cell_out[i]["rank"], f"summary cell {i}")

    res = dict(purpose="independent check of the A17 records and recomputation of A17.6 (scripts/a17_verify.py)",
               problems=problems, notes=notes, targets=targets_out, cells=cell_out, scales=scales,
               tie_sensitivity=dict(description="bands rebuilt with r/m ties kept in record order instead of "
                                    "the a11_control_summary.json sort", **tie_sensitivity),
               trained=dict(n=len(tr), max_excluded_fraction_dev=max_exc_dev, max_sigma_ratio_rel_dev=max_ratio_dev),
               frac_below_control_p5="descriptive; not part of the A17.6 rule")
    dest = Path(out_path) if out_path else EXT / "a17_verify.json"
    if dest.exists() and not print_only:
        sys.exit(f"refusing to overwrite {dest}")
    if not print_only:
        dest.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(problems=problems, notes=notes,
                          outcomes={sc: scales[sc]["outcome"] for sc in SCALES},
                          tie_sensitivity=tie_sensitivity), indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

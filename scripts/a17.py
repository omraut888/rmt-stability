"""Amendment 17: detected-rank-matched Gaussian controls, and the trained side for every band matrix.

Subcommands (all write to --out-dir, default $RMT_OUTPUT_DIR / $RMT_ROOT/outputs / results/extension,
and refuse to overwrite an existing record there or in results/extension/):

  targets                 check that the A17.2 targets reproduce from the committed records
  sweep   --cell ii       A17.3 steps 1-6: planted-rank sweep for one of the 36 cells
                          -> a17_sweep_cell<ii>.json (resumable from a .partial.json)
  confirm --cell ii       A17.3 step 7 and A17.5: 100 confirmation replicates at the chosen rank
                          (reads a17_sweep_cell<ii>.json from --in-dir) -> a17_control_cell<ii>.json
  trained --model m       A17.4: curve summaries of every trained matrix of the six shapes, step72000
                          and step143000 (160m reads the cached weights; 1b, 1.4b and 12b read the
                          extension's ext_<m>_<step>_full.json from --src-dir) -> a17_trained_<m>.json
  summary --in-dir d      A17.6: matched status, per-band and per-shape separation, the outcome for
                          each scale -> a17_summary.json

Everything else (noise, Haar factors, strength families, pipeline, gate thresholds, ECDF curves,
fixed-fraction statistic and thresholds) is imported unchanged from scripts/a11.py.
"""
import argparse
import json
import math
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import a11
import outputs
from derive_regime_thresholds import estimate_sigma, load_thresholds, thread_settings
from extension_stats import matrix_record
from robustness_best_mp_fit import best_mp_fit

SEED_TAG = 17
C_GRID = [1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00, 3.50]  # k = 0..8
C_EXT = [4.00, 5.00]  # k = 9, 10, used only if every grid point detects less than the target
K_INTERP = 99
SWEEP_REPS = 20
CONF_REPS = 100
TOL = 0.10
CAP = 0.75
SCALES = ("sigma_hat", "best_case")
MODELS = ("160m", "1b", "1.4b", "12b")
REVS = ("step72000", "step143000")
FS = [str(f) for f in a11.FF_FRACTIONS]

# A17.2, fixed in the amendment; targets() must reproduce them to four decimals.
TARGETS = {"768x768": (0.0853, 0.1302, 0.1895), "768x3072": (0.0677, 0.1048, 0.1257),
           "2048x2048": (0.0684, 0.1016, 0.1243), "2048x8192": (0.0559, 0.1089, 0.1289),
           "5120x5120": (0.0759, 0.1037, 0.1315), "5120x20480": (0.0973, 0.1221, 0.1459)}


# ---------- targets and bands ----------

def band_members(shape, committed=None):
    """{band: [keys]} for the trained matrices of a shape: tertiles of observed r/m, as in A11.1/A14.2."""
    rows = sorted(a11.trained_best_rows(shape, committed))
    return {lv: [rows[i][5] for i in b] for lv, b in zip(a11.RM_LEVELS, np.array_split(np.arange(len(rows)), 3))}


def targets(committed=None):
    """{shape: {band: median observed r/m}} recomputed from the committed records."""
    out = {}
    for s in a11.SHAPES:
        rows = sorted(a11.trained_best_rows(s, committed))
        rm = np.array([r[0] for r in rows])
        out[s] = {lv: float(np.median(rm[b])) for lv, b in zip(a11.RM_LEVELS, np.array_split(np.arange(len(rows)), 3))}
    return out


def check_targets(committed=None):
    got = targets(committed)
    bad = [(s, lv, round(got[s][lv], 4), TARGETS[s][i]) for s in a11.SHAPES for i, lv in enumerate(a11.RM_LEVELS)
           if round(got[s][lv], 4) != TARGETS[s][i]]
    if bad:
        raise SystemExit(f"A17.2 targets do not reproduce: {bad}")
    return got


def target_of(index):
    c = a11.cells()[index]
    return TARGETS[c["shape"]][a11.RM_LEVELS.index(c["level"])]


# ---------- tuning rule (pure functions) ----------

def planted_rank(c, t, m):
    return int(min(round(c * t * m), math.floor(CAP * m)))


def within(d, t):
    return abs(d - t) <= TOL * t


def nearest(points, t):
    """points: [(k, rank, D)]. The point whose median detected fraction is nearest t (lowest k on ties)."""
    return min(points, key=lambda p: (abs(p[2] - t), p[0]))


def interp_rank(points, t):
    """Rank interpolated linearly in D between the adjacent grid points (by rank) that bracket t; None if none."""
    pts = sorted(points, key=lambda p: p[1])
    for (k0, r0, d0), (k1, r1, d1) in zip(pts, pts[1:]):
        if d0 <= t <= d1 and d1 > d0:
            return int(round(r0 + (t - d0) * (r1 - r0) / (d1 - d0)))
    return None


def tune(evaluate, t, m):
    """A17.3 steps 1-6. evaluate(k, rank) -> median detected fraction over the sweep replicates.

    Returns (decision, points) with decision = dict(status 'matched'|'unmatched', rank, k, reason)."""
    points = [(k, planted_rank(c, t, m), None) for k, c in enumerate(C_GRID)]
    points = [(k, r, evaluate(k, r)) for k, r, _ in points]
    if all(p[2] < t for p in points):
        points += [(9 + i, planted_rank(c, t, m), None) for i, c in enumerate(C_EXT)]
        points = [p if p[2] is not None else (p[0], p[1], evaluate(p[0], p[1])) for p in points]
    k, r, d = nearest(points, t)
    if within(d, t):
        return dict(status="matched", rank=r, k=k, median_detected=d, reason="grid point"), points
    ri = interp_rank(points, t)
    if ri is None:
        return dict(status="unmatched", rank=None, k=None, median_detected=None,
                    reason="no grid point within tolerance and no bracketing pair"), points
    di = evaluate(K_INTERP, ri)
    points.append((K_INTERP, ri, di))
    if within(di, t):
        return dict(status="matched", rank=ri, k=K_INTERP, median_detected=di, reason="interpolated"), points
    return dict(status="unmatched", rank=None, k=None, median_detected=di,
                reason="interpolated rank outside tolerance"), points


# ---------- simulation ----------

def cell_setup(index, committed=None):
    c = a11.cells()[index]
    m, n = a11.mn(c["shape"])
    xh = a11.load_xhat(c["shape"], committed) if c["family"] == "S2" else None
    th = load_thresholds([c["shape"]])[c["shape"]]
    return c, m, n, xh, th


def simulate(family, rank, m, n, xh, th, rng):
    """(record, singular values) for one control matrix: A11.1 strengths, noise and pipeline, unchanged."""
    x = a11.strengths(family, rank, m / n, rng, xh)
    return matrix_record(a11.control_matrix(m, n, x, rng), th)


def sweep_seed(index, k, j):
    return np.random.default_rng(np.random.SeedSequence([SEED_TAG, 0, index, k, j]))


def conf_seed(index, j):
    return np.random.default_rng(np.random.SeedSequence([SEED_TAG, 1, index, j]))


def run_sweep(index, out, reps=SWEEP_REPS, committed=None, log=print):
    c, m, n, xh, th = cell_setup(index, committed)
    t = target_of(index)
    name = f"a17_sweep_cell{index:02d}"
    final, partial = out / f"{name}.json", out / f"{name}.partial.json"
    outputs.refuse_existing(out, [final.name])
    done = json.loads(partial.read_text())["replicates"] if partial.exists() else []
    t0 = time.time()

    def evaluate(k, rank):
        have = [d for d in done if d["k"] == k and d["rank"] == rank]
        for j in range(len(have), reps):
            rec, _ = simulate(c["family"], rank, m, n, xh, th, sweep_seed(index, k, j))
            row = dict(k=k, rank=rank, rep=j, r_tw99=rec["r_tw99"], detected=rec["r_tw99"] / m)
            done.append(row)
            have.append(row)
            partial.write_text(json.dumps(dict(cell=c, replicates=done)))
            log(f"sweep cell {index:02d} {c['shape']} {c['level']} {c['family']} k {k} r {rank} rep {j:2d} "
                f"| detected {row['detected']:.4f} (target {t:.4f})")
        return float(np.median([d["detected"] for d in have]))

    decision, points = tune(evaluate, t, m)
    res = dict(amendment="A17.3", cell=c, m=m, n=n, target=t, tolerance=TOL, reps=reps, grid=C_GRID, extension=C_EXT,
               points=[dict(k=k, rank=r, median_detected=d) for k, r, d in points], decision=decision,
               seed=f"SeedSequence([{SEED_TAG}, 0, {index}, k, rep])", code_commit=a11._commit(),
               host=socket.gethostname(), threads=thread_settings(),
               finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
               replicates=done)
    final.write_text(json.dumps(res, indent=1))
    partial.unlink(missing_ok=True)
    log(f"wrote {final} | {decision}")
    return res


def true_sigma_ratio(s, m, n):
    """sigma / sigma_hat for the known noise scale (entries N(0, 1/n), so sigma = 1/sqrt(n))."""
    return float((1 / math.sqrt(n)) / estimate_sigma(s, m, n))


def run_confirm(index, out, in_dir, reps=CONF_REPS, committed=None, log=print):
    committed = Path(committed or a11.COMMITTED)
    c, m, n, xh, th = cell_setup(index, committed)
    t = target_of(index)
    sw = json.loads((Path(in_dir) / f"a17_sweep_cell{index:02d}.json").read_text())
    name = f"a17_control_cell{index:02d}"
    final, partial = out / f"{name}.json", out / f"{name}.partial.json"
    outputs.refuse_existing(out, [final.name])
    if sw["decision"]["status"] != "matched":
        res = dict(amendment="A17.3", cell=c, target=t, status="unmatched", reason=sw["decision"]["reason"],
                   code_commit=a11._commit(), replicates=[])
        final.write_text(json.dumps(res, indent=1))
        log(f"wrote {final} | unmatched in the sweep, no confirmation run")
        return res
    rank = sw["decision"]["rank"]
    ffth = json.loads((committed / f"a11_ff_thresholds_{c['shape']}.json").read_text())["thresholds"]
    done = json.loads(partial.read_text())["replicates"] if partial.exists() else []
    t0 = time.time()
    for j in range(len(done), reps):
        rec, s = simulate(c["family"], rank, m, n, xh, th, conf_seed(index, j))
        ratios = dict(sigma_hat=1.0, best_case=rec["sigma_ratio"], true_sigma=true_sigma_ratio(s, m, n))
        row = dict(rep=j, r_tw99=rec["r_tw99"], detected=rec["r_tw99"] / m, bulk_ks=rec["bulk_ks"],
                   best_ks=rec["best_ks"], sigma_ratio=rec["sigma_ratio"], pass_a=rec["pass_a"],
                   pass_a_best=rec["pass_a_best"], pass_b=rec["pass_b"],
                   curves={k: a11.curve_summary(a11.ecdf_curves(s, m, n, v)) for k, v in ratios.items()},
                   ff={})
        for f in a11.FF_FRACTIONS:
            ks, ratio = a11.ff_ks(s, m, n, f)
            q = ffth[str(f)]["q99"]
            row["ff"][str(f)] = dict(ks=ks, sigma_ratio=ratio, threshold=q, passes=bool(ks <= q))
        done.append(row)
        partial.write_text(json.dumps(dict(cell=c, replicates=done)))
        log(f"confirm cell {index:02d} {c['shape']} {c['level']} {c['family']} r {rank} rep {j:3d} | detected "
            f"{row['detected']:.4f} | peak {row['curves']['sigma_hat']['max_pos_at']:.3f}")
    med = float(np.median([d["detected"] for d in done]))
    res = dict(amendment="A17.3", cell=c, m=m, n=n, target=t, rank=rank, reps=reps, median_detected=med,
               status="matched" if within(med, t) else "unmatched", thresholds=th,
               seed=f"SeedSequence([{SEED_TAG}, 1, {index}, rep])", code_commit=a11._commit(),
               host=socket.gethostname(), threads=thread_settings(),
               finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
               replicates=done)
    final.write_text(json.dumps(res, indent=1))
    partial.unlink(missing_ok=True)
    log(f"wrote {final} | {res['status']} (median detected {med:.4f}, target {t:.4f})")
    return res


# ---------- trained side ----------

def trained_key(model, rev, key):
    """The key a11.trained_best_rows uses for this matrix."""
    return f"{model}/{rev}/{key}"


def run_trained(model, out, src_dir, log=print):
    name = f"a17_trained_{model}.json"
    outputs.refuse_existing(out, [name])
    res = dict(amendment="A17.4", model=model, code_commit=a11._commit(), host=socket.gethostname(), matrices={})
    t0 = time.time()
    for rev in REVS:
        for k, (t, shape, s) in a11.spectra(model, rev, src_dir).items():
            if shape not in a11.SHAPES:
                continue
            m, n = a11.mn(shape)
            ratio = best_mp_fit(a11._Spectrum(m, n), s)[1]
            res["matrices"][trained_key(model, rev, k)] = dict(
                type=t, shape=shape, sigma_ratio=ratio,
                curves=dict(sigma_hat=a11.curve_summary(a11.ecdf_curves(s, m, n, 1.0)),
                            best_case=a11.curve_summary(a11.ecdf_curves(s, m, n, ratio))))
        log(f"trained {model} {rev} done")
    res["runtime_s"] = round(time.time() - t0, 1)
    (out / name).write_text(json.dumps(res))
    log(f"wrote {out / name} ({len(res['matrices'])} matrices)")
    return res


# ---------- outcome rule (A17.6) ----------

def band_result(trained_locs, control_locs):
    """Separation of one band at one scale; control_locs from both families' matched cells."""
    cmin = float(np.min(control_locs))
    med = float(np.median(trained_locs))
    return dict(n_trained=len(trained_locs), n_controls=len(control_locs), trained_median=med, control_min=cmin,
                control_p5=float(np.percentile(control_locs, 5)), separated=bool(med < cmin),
                frac_below_control_min=float(np.mean(np.asarray(trained_locs) < cmin)))


def shape_result(bands):
    """bands: {band: band_result or None (not counted)}."""
    counted = {lv: b for lv, b in bands.items() if b is not None}
    count = len(counted) >= 2
    return dict(counted=count, n_counted_bands=len(counted),
                separated=bool(count and all(b["separated"] for b in counted.values())))


def outcome(shapes):
    """shapes: {shape: shape_result}. A, B, C or undetermined (A17.6)."""
    counted = [s for s in shapes.values() if s["counted"]]
    if len(counted) < 4:
        return "undetermined"
    sep = sum(s["separated"] for s in counted)
    if sep == len(counted):
        return "A"
    if sep <= 2:
        return "B"
    return "C"


def summarize(in_dir, out, committed=None):
    in_dir = Path(in_dir)
    outputs.refuse_existing(out, ["a17_summary.json"])
    ctrl = {i: json.loads((in_dir / f"a17_control_cell{i:02d}.json").read_text()) for i in range(36)}
    trained = {}
    for m in MODELS:
        trained.update(json.loads((in_dir / f"a17_trained_{m}.json").read_text())["matrices"])
    cell_of = {(c["shape"], c["level"], c["family"]): c["index"] for c in a11.cells()}
    res = dict(amendment="A17.6", targets={s: dict(zip(a11.RM_LEVELS, TARGETS[s])) for s in a11.SHAPES},
               cells={i: dict(status=ctrl[i]["status"], rank=ctrl[i].get("rank"),
                              median_detected=ctrl[i].get("median_detected"), target=ctrl[i]["target"])
                      for i in ctrl},
               scales={})
    for scale in SCALES:
        shapes = {}
        for s in a11.SHAPES:
            members = band_members(s, committed)
            bands = {}
            for lv in a11.RM_LEVELS:
                idx = [cell_of[(s, lv, f)] for f in a11.FAMILIES]
                if any(ctrl[i]["status"] != "matched" for i in idx):
                    bands[lv] = None
                    continue
                missing = [k for k in members[lv] if k not in trained]
                if missing:
                    raise SystemExit(f"trained records lack {len(missing)} matrices of {s} {lv}, e.g. {missing[0]}")
                tl = [trained[k]["curves"][scale]["max_pos_at"] for k in members[lv]]
                cl = [r["curves"][scale]["max_pos_at"] for i in idx for r in ctrl[i]["replicates"]]
                bands[lv] = band_result(tl, cl)
            shapes[s] = dict(bands=bands, **shape_result(bands))
        res["scales"][scale] = dict(shapes=shapes, outcome=outcome({s: v for s, v in shapes.items()}))
    res["code_commit"] = a11._commit()
    (out / "a17_summary.json").write_text(json.dumps(res, indent=1))
    print({k: v["outcome"] for k, v in res["scales"].items()}, f"wrote {out / 'a17_summary.json'}")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets")
    for name in ("sweep", "confirm"):
        q = sub.add_parser(name)
        q.add_argument("--cell", type=int, required=True, choices=range(36))
        if name == "confirm":
            q.add_argument("--in-dir", help="folder with a17_sweep_cell<ii>.json (default: the output folder)")
        outputs.add_out_dir(q)
    q = sub.add_parser("trained")
    q.add_argument("--model", required=True, choices=MODELS)
    q.add_argument("--src-dir", help="folder with ext_<m>_<step>_full.json (1b, 1.4b, 12b; default: output folder)")
    outputs.add_out_dir(q)
    q = sub.add_parser("summary")
    q.add_argument("--in-dir", required=True)
    outputs.add_out_dir(q)
    a = p.parse_args(argv)
    if a.cmd == "targets":
        got = check_targets()
        print(json.dumps({s: {lv: round(v, 4) for lv, v in d.items()} for s, d in got.items()}))
        return 0
    out = outputs.out_dir(a.out_dir)
    print(f"a17 {a.cmd} | output {out} | threads {thread_settings()} | host {socket.gethostname()}", flush=True)
    check_targets()
    if a.cmd == "sweep":
        run_sweep(a.cell, out)
    elif a.cmd == "confirm":
        run_confirm(a.cell, out, Path(a.in_dir or out))
    elif a.cmd == "trained":
        run_trained(a.model, out, Path(a.src_dir or out))
    else:
        summarize(a.in_dir, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

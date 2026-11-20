"""Amendment 11: rank-matched Gaussian control (A11.1) and two descriptive analyses (A11.2, A11.3).

Subcommands (outputs to --out-dir, default $RMT_OUTPUT_DIR, else $RMT_ROOT/outputs):

  xhat --model {160m,1b,12b}
      S2 strengths (A11.1). For every step143000 matrix, x_hat = BBP inversion of each
      normalised singular value above the MP edge (rmt.spiked.signal_from_observed), divided by
      x_c = beta^(1/4). 1b and 12b read ext_<model>_step143000_full.json (on Explorer); 160m
      reads the cached Stage 1 weights (local). Output: a11_xhat_<model>.json. These three
      files are committed to results/extension/ before `control` runs.
  control --cell i            (i = 0..35; one Slurm array task per cell)
      100 matrices Y = U diag(x) V^T + Z for one (shape, r level, strength family), each run
      through extension_stats.matrix_record against the committed thresholds.
      Output: a11_control_cell<ii>.json (resumable from a11_control_cell<ii>.partial.json).
  control-summary --in-dir D
      Pass rates with Wilson 95% intervals, the A11.1 labels per cell, the A11.1 outcome per
      family, the A13 decision (if S1 and S2 disagree, the more conservative family decides,
      overall and cell by cell), and the trained matrices of each shape in the matching r/m band.
      Output: a11_control_summary.json.
  control-secondary --in-dir D
      The secondary statistic: best-case (a) per cell next to the trained matrices of the same shape
      and r/m band (best-case KS / threshold), with the planted-versus-observed rank caveat. Does not
      decide the claim. Output: a11_control_secondary.json (refuses to overwrite).
  control-desc --cell i [--reps 10]      (A15; cells 0-23 on the Mac, 24-35 on Explorer)
      Re-simulates replicates 0..9 of an A11.1 cell from its seeds, checks each against the committed
      cell record, then computes ECDF - MP curves (sigma_hat, best-case sigma) and the A11.3 statistic.
      Output: a11_control_desc_cell<ii>.json (refuses to overwrite; resumable from .partial.json).
  ecdf --model {160m,1b,12b}
      A11.2 signed ECDF - MP curves for the representative matrix of each type.
      Output: a11_ecdf_<model>.json.
  ff-thresholds --shape SHAPE
      A11.3 thresholds: the fixed-retained-fraction statistic on Gaussian + 6-spike matrices.
      Output: a11_ff_thresholds_<shape>.json (committed before ff-real).
  ff-real --model {160m,1b,1.4b,6.9b,12b}
      A11.3 statistic on every step72000 and step143000 matrix, with pass flags.
      Output: a11_ff_<model>.json.

All of this is exploratory (A11): no earlier verdict depends on it.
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
from scipy.stats import norm

import outputs
from derive_regime_thresholds import _normalised_sq_sv, load_thresholds, quantile_ci, thread_settings, xs as SPIKES
from extension_stats import matrix_record
from rmt.mp import mp_cdf, mp_edges
from rmt.spiked import bbp_threshold, signal_from_observed, tw_edge_threshold
from robustness_best_mp_fit import GRID, REFINE, best_mp_fit

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = outputs.COMMITTED_DIR
TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]

# A11.1: shapes, and r/m at the 10th, 50th and 90th percentiles of the trained matrices
# (step72000 and step143000 together; 768 from 160M, 2048 from 1B and 1.4B, 5120 from 12B).
SHAPES = ["768x768", "768x3072", "2048x2048", "2048x8192", "5120x5120", "5120x20480"]
SHAPE_SOURCE = {"768x768": ("160m",), "768x3072": ("160m",), "2048x2048": ("1b", "1.4b"),
                "2048x8192": ("1b", "1.4b"), "5120x5120": ("12b",), "5120x20480": ("12b",)}
XHAT_MODEL = {"768": "160m", "2048": "1b", "5120": "12b"}
RM_LEVELS = ["p10", "p50", "p90"]
RM_TABLE = {  # A11 "What had been read" table; r = round(q * m)
    "768x768": dict(p10=0.080, p50=0.130, p90=0.218), "768x3072": dict(p10=0.057, p50=0.105, p90=0.127),
    "2048x2048": dict(p10=0.042, p50=0.102, p90=0.133), "2048x8192": dict(p10=0.041, p50=0.109, p90=0.132),
    "5120x5120": dict(p10=0.066, p50=0.104, p90=0.140), "5120x20480": dict(p10=0.089, p50=0.122, p90=0.148)}
FAMILIES = ["S1", "S2"]
REPS = 100
S1_RANGE = (0.5, 4.0)  # x / x_c, log-uniform
EDGE_LO, EDGE_HI = GRID[1], GRID[-2]  # A11.0: within the first grid step of either end
FF_FRACTIONS = [0.5, 0.6, 0.7, 0.8, 0.9]
FF_SHAPES = {"768x768": 1000, "768x3072": 1000, "2048x2048": 1000, "2048x8192": 1000,
             "4096x4096": 200, "4096x16384": 200, "5120x5120": 200, "5120x20480": 200}
SEED_TAG = 11  # A11; the threshold simulations use plain integer seeds 0.. (A1.5, A9.2)


def mn(shape):
    m, n = map(int, shape.split("x"))
    return m, n


# ---------- records ----------

def trained_rows(shape, committed=None):
    """(r/m, passes gate (a)) for the trained matrices of a shape at step72000 and step143000."""
    committed = Path(committed or COMMITTED)
    m, _ = mn(shape)
    sq = shape.split("x")[0] == shape.split("x")[1]
    out = []
    for model in SHAPE_SOURCE[shape]:
        for rev in ("step72000", "step143000"):
            if model == "160m":
                d = json.loads((ROOT / "results" / "stage1" / f"summary_trajectory_{model}.json").read_text())
                thr = {a.split("x")[0] == a.split("x")[1]: v["ks_q99"] for a, v in d["settings"]["thresholds"].items()}[sq]
                for t, v in d["summary"].items():
                    if (not t.startswith("mlp")) == sq:
                        out += [(r / m, ks <= thr) for r, ks in zip(v[rev]["r_tw99"]["per_layer"],
                                                                     v[rev]["bulk_ks"]["per_layer"])]
            else:
                rec = json.loads((committed / f"ext_{model}_{rev}.json").read_text())
                out += [(c["r_tw99"] / m, c["pass_a"]) for c in rec["matrices"].values() if c["shape"] == shape]
    return out


def trained_rm(shape, committed=None):
    return np.array([r for r, _ in trained_rows(shape, committed)])


def rm_quantiles(shape, committed=None):
    return dict(zip(RM_LEVELS, np.percentile(trained_rm(shape, committed), [10, 50, 90]).tolist()))


# ---------- A11.1 ----------

def cells():
    """The 36 cells in a fixed order: shape, then r level, then family."""
    return [dict(index=i, shape=s, level=lv, family=f)
            for i, (s, lv, f) in enumerate((s, lv, f) for s in SHAPES for lv in RM_LEVELS for f in FAMILIES)]


def rng_for(cell_index, rep):
    return np.random.default_rng(np.random.SeedSequence([SEED_TAG, cell_index, rep]))


def strengths(family, r, beta, rng, xhat_over_xc=None):
    xc = bbp_threshold(beta)
    if family == "S1":
        lo, hi = np.log10(S1_RANGE[0]), np.log10(S1_RANGE[1])
        return xc * 10 ** rng.uniform(lo, hi, r)
    if xhat_over_xc is None or len(xhat_over_xc) == 0:
        raise ValueError("S2 needs the committed x_hat values of this shape")
    return xc * rng.choice(np.asarray(xhat_over_xc), size=r, replace=True)


def control_matrix(m, n, x, rng):
    """Y = U diag(x) V^T + Z, U and V Haar (QR of Gaussians), Z_ij ~ N(0, 1/n)."""
    r = len(x)
    U = np.linalg.qr(rng.standard_normal((m, r)))[0]
    V = np.linalg.qr(rng.standard_normal((n, r)))[0]
    return (U * x) @ V.T + rng.standard_normal((m, n)) / np.sqrt(n)


def load_xhat(shape, committed=None):
    path = Path(committed or COMMITTED) / f"a11_xhat_{XHAT_MODEL[shape.split('x')[0]]}.json"
    if not path.exists():
        raise SystemExit(f"no committed {path.name}: run `a11.py xhat` and commit it first (A11.4)")
    return np.array(json.loads(path.read_text())["shapes"][shape]["x_over_xc"])


def run_cell(index, out, reps=REPS, committed=None, log=print):
    cell = cells()[index]
    shape, m_n = cell["shape"], mn(cell["shape"])
    m, n = m_n
    beta = m / n
    q = RM_TABLE[shape][cell["level"]]
    r = int(round(q * m))
    xh = load_xhat(shape, committed) if cell["family"] == "S2" else None
    th = load_thresholds([shape])[shape]
    name = f"a11_control_cell{index:02d}"
    final, partial = out / f"{name}.json", out / f"{name}.partial.json"
    if final.exists():
        raise SystemExit(f"refusing to overwrite {final}")
    done = json.loads(partial.read_text())["matrices"] if partial.exists() else []
    t0 = time.time()
    for j in range(len(done), reps):
        rng = rng_for(index, j)
        x = strengths(cell["family"], r, beta, rng, xh)
        rec, s = matrix_record(control_matrix(m, n, x, rng), th)
        rec = {k: rec[k] for k in ("bulk_ks", "best_ks", "sigma_ratio", "n_bulk", "r_at_best", "bulk_ipr",
                                   "r_tw99", "pass_a", "pass_a_best", "pass_b")}
        rec.update(rep=j, planted_r=r, n_above_bbp=int(np.sum(x > bbp_threshold(beta))),
                   sigma_ratio_at_edge_a11=bool(rec["sigma_ratio"] <= EDGE_LO or rec["sigma_ratio"] >= EDGE_HI))
        done.append(rec)
        partial.write_text(json.dumps(dict(cell=cell, matrices=done)))
        log(f"cell {index:02d} {shape} {cell['level']} {cell['family']} rep {j:3d} | r {r} | KS/thr "
            f"{rec['bulk_ks'] / th['ks_q99']:.2f} ({'P' if rec['pass_a'] else 'F'}) | best {rec['best_ks'] / th['ks_q99']:.2f}"
            f" at {rec['sigma_ratio']:.3f} | IPR {'P' if rec['pass_b'] else 'F'} | r_tw99 {rec['r_tw99']}")
    res = dict(amendment="A11.1", cell=cell, m=m, n=n, rank=r, rm_quantile=q, reps=reps, thresholds=th,
               seed=f"SeedSequence([{SEED_TAG}, {index}, rep])", code_commit=_commit(), host=socket.gethostname(),
               threads=thread_settings(), finished=datetime.now().isoformat(timespec="seconds"),
               runtime_s=round(time.time() - t0, 1), matrices=done)
    final.write_text(json.dumps(res, indent=1))
    partial.unlink(missing_ok=True)
    log(f"wrote {final}")
    return res


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def label(k, n):
    """A11.1: 'mostly pass', 'mostly fail' or 'intermediate' for k passes in n."""
    p, (lo, hi) = k / n, wilson(k, n)
    if p >= 0.8 and lo >= 0.5:
        return "mostly pass"
    if p <= 0.2 and hi <= 0.5:
        return "mostly fail"
    return "intermediate"


def outcome(labels):
    """A11.1 outcome for one family from {(shape, level): label of gate (a)}."""
    if all(labels[(s, "p50")] == "mostly pass" and labels[(s, "p10")] == "mostly pass" for s in SHAPES):
        return 1
    if sum(labels[(s, "p50")] == "mostly fail" for s in SHAPES) >= 4:
        return 2
    return 3


# A13: if S1 and S2 disagree, the more conservative result decides (the family whose controls fail more).
OUTCOME_RANK = {1: 0, 3: 1, 2: 2}  # 1 claim stands < 3 intermediate < 2 claim narrowed
LABEL_RANK = {"mostly pass": 0, "intermediate": 1, "mostly fail": 2}


def decide(outcomes, labels):
    """A13 tie-break. outcomes: {family: 1, 2, 3 or None}; labels: {family: {(shape, level): label}}.

    Returns the deciding outcome and family, and for each cell the label that scopes the claim
    (the more failing of the two families' labels). None until both families are complete."""
    if any(outcomes.get(f) is None for f in FAMILIES):
        return dict(outcome=None, decided_by=None, cells=None)
    o1, o2 = outcomes["S1"], outcomes["S2"]
    if o1 == o2:
        by = "S1 and S2 agree"
    else:
        by = "S1" if OUTCOME_RANK[o1] > OUTCOME_RANK[o2] else "S2"
    cells = {k: max((labels[f][k] for f in FAMILIES), key=LABEL_RANK.get) for k in labels["S1"]}
    return dict(outcome=max(o1, o2, key=OUTCOME_RANK.get), decided_by=by, cells=cells)


def summarize_control(in_dir, out, committed=None):
    res = dict(amendment="A11.1", cells={}, missing=[], outcome={})
    labs = {f: {} for f in FAMILIES}
    for c in cells():
        p = Path(in_dir) / f"a11_control_cell{c['index']:02d}.json"
        if not p.exists():
            res["missing"].append(c["index"])
            continue
        d = json.loads(p.read_text())
        mats, m = d["matrices"], d["m"]
        n = len(mats)
        row = dict(cell=c, rank=d["rank"], planted_rm=d["rank"] / m)
        for g in ("pass_a", "pass_a_best", "pass_b"):
            k = sum(x[g] for x in mats)
            row[g] = dict(k=k, n=n, rate=k / n, wilson=wilson(k, n), label=label(k, n))
        for key, vals in (("observed_rm", [x["r_tw99"] / m for x in mats]), ("sigma_ratio", [x["sigma_ratio"] for x in mats]),
                          ("retained_fraction", [x["n_bulk"] / m for x in mats])):
            row[key] = dict(zip(("p10", "median", "p90"), np.percentile(vals, [10, 50, 90]).tolist()))
        row["at_edge_a11"] = sum(x["sigma_ratio_at_edge_a11"] for x in mats)
        res["cells"][str(c["index"])] = row
        labs[c["family"]][(c["shape"], c["level"])] = row["pass_a"]["label"]
    for f in FAMILIES:
        res["outcome"][f] = outcome(labs[f]) if len(labs[f]) == len(SHAPES) * len(RM_LEVELS) else None
    d = decide(res["outcome"], labs)
    res["decision"] = dict(rule="A13: if S1 and S2 disagree, the family whose controls fail more decides; both are reported",
                           outcome=d["outcome"], decided_by=d["decided_by"],
                           scoped_cell_labels=None if d["cells"] is None else
                           {f"{s}/{lv}": lab for (s, lv), lab in d["cells"].items()})
    res["trained"] = {}
    for s in SHAPES:
        rows = sorted(trained_rows(s, committed))
        bands = np.array_split(np.arange(len(rows)), 3)  # tertiles of observed r/m: the p10, p50, p90 bands
        res["trained"][s] = {lv: dict(n=len(b), rm_range=[rows[b[0]][0], rows[b[-1]][0]],
                                      pass_a_rate=float(np.mean([rows[i][1] for i in b])))
                             for lv, b in zip(RM_LEVELS, bands)}
    (out / "a11_control_summary.json").write_text(json.dumps(res, indent=1))
    return res


# ---------- A11.1 secondary: best-case (a), controls next to trained matrices ----------

def trained_best_rows(shape, committed=None):
    """trained_rows plus best-case (a): (r/m, pass_a, best_ks / threshold, pass_a_best, sigma_ratio, key).

    Same matrices in the same order as trained_rows; 160M best-case values come from
    results/stage1/summary_best_mp_fit.json, the others from the extension records."""
    committed = Path(committed or COMMITTED)
    m, _ = mn(shape)
    sq = shape.split("x")[0] == shape.split("x")[1]
    out = []
    for model in SHAPE_SOURCE[shape]:
        for rev in ("step72000", "step143000"):
            if model == "160m":
                tr = json.loads((ROOT / "results" / "stage1" / f"summary_trajectory_{model}.json").read_text())["summary"]
                bf = json.loads((ROOT / "results" / "stage1" / "summary_best_mp_fit.json").read_text())["models"][model]["matrices"]
                for t, v in tr.items():
                    if (not t.startswith("mlp")) == sq:
                        for i, r in enumerate(v[rev]["r_tw99"]["per_layer"]):
                            b = bf[f"{rev}/{t}/{i}"]
                            assert b["shape"] == shape
                            out.append((r / m, b["pass_a"], b["best_ks"] / b["ks_threshold"], b["pass_a_best"],
                                        b["sigma_ratio"], f"{model}/{rev}/{t}/{i}"))
            else:
                rec = json.loads((committed / f"ext_{model}_{rev}.json").read_text())
                out += [(c["r_tw99"] / m, c["pass_a"], c["best_ks"] / c["ks_threshold"], c["pass_a_best"],
                         c["sigma_ratio"], f"{model}/{rev}/{k}") for k, c in rec["matrices"].items() if c["shape"] == shape]
    return out


def _q(v):
    return dict(zip(("min", "p10", "median", "p90", "max"), np.percentile(v, [0, 10, 50, 90, 100]).tolist()))


def control_secondary(in_dir, out, committed=None):
    """Best-case (a) of each control cell next to the trained matrices of the same shape and r/m band.

    Bands are those of control-summary (tertiles of observed r/m, same sort). Descriptive only:
    best-case (a) does not decide the A11.1 claim, which is read from a11_control_summary.json."""
    p = out / "a11_control_secondary.json"
    outputs.refuse_existing(out, [p.name])
    import hashlib
    res = dict(amendment="A11.1 (secondary statistic)", code_commit=_commit(),
               code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               note="Best-case (a) is secondary under A11.1 and does not decide the claim. The decided outcome "
                    "is in a11_control_summary.json (A13 decision).",
               bands="tertiles of observed r/m (TW99 count at sigma_hat), as in a11_control_summary.json 'trained'",
               cells={}, trained={}, planted_vs_observed={})
    ratio_med = {f: [] for f in FAMILIES}
    for c in cells():
        d = json.loads((Path(in_dir) / f"a11_control_cell{c['index']:02d}.json").read_text())
        mats, thr = d["matrices"], d["thresholds"]["ks_q99"]
        k = sum(x["pass_a_best"] for x in mats)
        obs = np.array([x["r_tw99"] / x["planted_r"] for x in mats])
        ratio_med[c["family"]].append(float(np.median(obs)))
        res["cells"][f"{c['shape']}/{c['level']}/{c['family']}"] = dict(
            index=c["index"], rank=d["rank"], pass_a_best=dict(k=k, n=len(mats), wilson=wilson(k, len(mats)),
                                                               label=label(k, len(mats))),
            best_ks_over_threshold=_q([x["best_ks"] / thr for x in mats]),
            observed_over_planted_rank=_q(obs))
    for s in SHAPES:
        rows = trained_best_rows(s, committed)
        order = sorted(range(len(rows)), key=lambda i: (rows[i][0], rows[i][1]))  # = sorted(trained_rows(s))
        rows = [rows[i] for i in order]
        res["trained"][s] = {}
        for lv, b in zip(RM_LEVELS, np.array_split(np.arange(len(rows)), 3)):
            band = [rows[i] for i in b]
            ctrl = {f: res["cells"][f"{s}/{lv}/{f}"]["best_ks_over_threshold"] for f in FAMILIES}
            tr = [r[2] for r in band]
            res["trained"][s][lv] = dict(
                n=len(band), rm_range=[band[0][0], band[-1][0]], pass_a_best=int(sum(r[3] for r in band)),
                best_ks_over_threshold=_q(tr),
                trained_median_over_control_median={f: float(np.median(tr) / ctrl[f]["median"]) for f in FAMILIES},
                trained_min_below_control_max={f: bool(min(tr) < ctrl[f]["max"]) for f in FAMILIES},
                passing_best_case=[r[5] for r in band if r[3]])
    lo = {f: min(v) for f, v in ratio_med.items()}
    hi = {f: max(v) for f, v in ratio_med.items()}
    res["planted_vs_observed"] = dict(
        per_cell_median_range={f: [lo[f], hi[f]] for f in FAMILIES},
        caveat=(f"The controls' TW99 counts are {lo['S1']:.2f}-{hi['S1']:.2f} (S1) and {lo['S2']:.2f}-{hi['S2']:.2f} "
                "(S2) of the planted r/m (range of per-cell medians), while trained matrices are banded by observed "
                "counts, so a trained matrix in a band likely carries more signal rank than the control in that band."))
    p.write_text(json.dumps(res, indent=1))
    return res


# ---------- S2 x_hat ----------

def xhat_over_xc(s, m, n):
    """x_hat / x_c for the singular values of one matrix above the MP edge (BBP inversion at sigma_hat)."""
    beta = m / n
    y = np.sqrt(_normalised_sq_sv(np.asarray(s, float), m, n))
    x = signal_from_observed(y, beta)
    return x[np.isfinite(x)] / bbp_threshold(beta)


def spectra(model, rev, out_dir):
    """{key: (type, shape, singular values)} for every matrix of a model at a revision."""
    if model == "160m":
        from pythia import config, load_layer, open_rev
        cfg = config(model)
        res = {}
        with open_rev(model, rev) as f:
            for i in range(cfg["num_hidden_layers"]):
                for t, Y in load_layer(f, i, cfg["num_attention_heads"]).items():
                    res[f"{t}/{i}"] = (t, f"{Y.shape[0]}x{Y.shape[1]}", np.linalg.svd(Y, compute_uv=False))
        return res
    p = Path(out_dir) / f"ext_{model}_{rev}_full.json"
    if not p.exists():
        raise SystemExit(f"no {p}: the extension's full records are on Explorer ($RMT_ROOT/outputs)")
    d = json.loads(p.read_text())
    return {k: (c["type"], c["shape"], np.array(d["singular_values"][k])) for k, c in d["matrices"].items()}


def run_xhat(model, out, src_dir):
    sp = spectra(model, "step143000", src_dir)
    by = {}
    for k, (t, shape, s) in sp.items():
        m, n = mn(shape)
        by.setdefault(shape, []).extend(np.round(xhat_over_xc(s, m, n), 6).tolist())
    res = dict(amendment="A11.1 (S2)", model=model, revision="step143000", code_commit=_commit(),
               note="x_hat from the BBP inversion applied to real matrices whose bulk is not MP: approximate "
                    "strengths that match observed outlier positions, not true signal strengths (A11.1).",
               shapes={s: dict(n=len(v), quantiles=dict(zip(("p10", "p25", "p50", "p75", "p90"),
                                                          np.percentile(v, [10, 25, 50, 75, 90]).tolist())),
                               frac_below_1=float(np.mean(np.array(v) < 1)), x_over_xc=v) for s, v in by.items()})
    p = out / f"a11_xhat_{model}.json"
    outputs.refuse_existing(out, [p.name])
    p.write_text(json.dumps(res))
    print({s: (v["n"], round(v["quantiles"]["p50"], 3)) for s, v in res["shapes"].items()}, f"wrote {p}")


# ---------- A11.2 ----------

def ecdf_curves(s, m, n, ratio, grid=400):
    """Signed ECDF - MP on a common grid, full spectrum and bulk (<= TW99), at sigma = ratio * sigma_hat."""
    beta = m / n
    lam = _normalised_sq_sv(np.asarray(s, float), m, n) / ratio ** 2
    tw = tw_edge_threshold(m, n, 0.99)
    lo, hi = mp_edges(beta)
    xs = np.linspace(0.0, max(hi * 1.25, min(float(lam.max()), tw * 2)), grid)
    theo = np.array([mp_cdf(x, beta) for x in xs])
    lam_s = np.sort(lam)
    bulk = lam_s[lam_s <= tw]
    full = np.searchsorted(lam_s, xs, side="right") / len(lam_s) - theo
    bulk_c = (np.searchsorted(bulk, xs, side="right") / max(len(bulk), 1) - theo) if len(bulk) else full * np.nan
    return dict(x=xs.tolist(), full=full.tolist(), bulk=bulk_c.tolist(), lambda_minus=lo, lambda_plus=hi,
                tau99=tw, excluded_fraction=float(1 - len(bulk) / m), sigma_ratio=ratio)


def representative(model, committed=None):
    """{type: (key, first failing revision)} by median bulk KS at step143000, from the committed records."""
    committed = Path(committed or COMMITTED)
    if model == "160m":
        d = json.loads((ROOT / "results" / "stage1" / f"summary_trajectory_{model}.json").read_text())
        revs = d["settings"]["revisions"]
        sq = {a.split("x")[0] == a.split("x")[1]: v["ks_q99"] for a, v in d["settings"]["thresholds"].items()}
        out = {}
        for t in TYPES:
            ks = np.array(d["summary"][t]["step143000"]["bulk_ks"]["per_layer"])
            i = int(np.argsort(ks)[len(ks) // 2])
            thr = sq[not t.startswith("mlp")]
            first = next((r for r in revs if d["summary"][t][r]["bulk_ks"]["per_layer"][i] > thr), None)
            out[t] = (f"{t}/{i}", first)
        return out, revs
    from extension_run import CHECKPOINTS
    recs = {r: json.loads((committed / f"ext_{model}_{r}.json").read_text())["matrices"] for r in CHECKPOINTS}
    out = {}
    for t in TYPES:
        keys = sorted((k for k, c in recs["step143000"].items() if c["type"] == t),
                      key=lambda k: recs["step143000"][k]["bulk_ks"])
        k = keys[len(keys) // 2]
        out[t] = (k, next((r for r in CHECKPOINTS if not recs[r][k]["pass_a"]), None))
    return out, CHECKPOINTS


def run_ecdf(model, out, src_dir, committed=None):
    rep, _ = representative(model, committed)
    need = sorted({r for _, first in rep.values() for r in ("step0", first, "step143000") if r},
                  key=lambda r: int(r[4:]))
    res = dict(amendment="A11.2", model=model, code_commit=_commit(), matrices={})
    for rev in need:
        sp = spectra(model, rev, src_dir)
        for t, (k, first) in rep.items():
            if rev not in ("step0", first, "step143000"):
                continue
            _, shape, s = sp[k]
            m, n = mn(shape)
            ratio = best_mp_fit(_Spectrum(m, n), s)[1]
            res["matrices"].setdefault(k, dict(type=t, shape=shape, first_failure=first, curves={}))
            res["matrices"][k]["curves"][rev] = dict(sigma_hat=ecdf_curves(s, m, n, 1.0), best_case=ecdf_curves(s, m, n, ratio))
    p = out / f"a11_ecdf_{model}.json"
    outputs.refuse_existing(out, [p.name])
    p.write_text(json.dumps(res))
    print(f"wrote {p}")


class _Spectrum:
    """Shape stand-in for best_mp_fit, which reads only Y.shape when the singular values are given."""

    def __init__(self, m, n):
        self.shape = (m, n)


# ---------- A11.3 ----------

_MPQ = {}


def mp_quantile_grid(beta, grid=2000):
    if beta not in _MPQ:
        lo, hi = mp_edges(beta)
        x = np.linspace(lo, hi, grid)
        _MPQ[beta] = (x, np.array([mp_cdf(v, beta) for v in x]))
    return _MPQ[beta]


def ff_ks_at(bulk_sorted, beta, f, ratio):
    """KS between the retained values / ratio^2 and MP truncated at its f-quantile, renormalised."""
    x, F = mp_quantile_grid(beta)
    z = bulk_sorted / ratio ** 2
    theo = np.minimum(F / f, 1.0)
    emp = np.searchsorted(z, x, side="right") / len(z)
    # retained mass beyond the MP upper edge counts against the fit: at x[-1], theo = 1
    return float(np.max(np.abs(emp - theo)))


def ff_ks(s, m, n, f):
    """(min over sigma of the fixed-fraction KS, minimising sigma / sigma_hat): A3.2 grid and refinement."""
    beta = m / n
    lam = np.sort(_normalised_sq_sv(np.asarray(s, float), m, n))
    bulk = lam[: int(math.ceil(f * m))]
    vals = np.array([ff_ks_at(bulk, beta, f, c) for c in GRID])
    j = int(np.argmin(vals))
    fine = np.linspace(GRID[max(j - 1, 0)], GRID[min(j + 1, len(GRID) - 1)], REFINE)
    fv = np.array([ff_ks_at(bulk, beta, f, c) for c in fine])
    return (float(fv.min()), float(fine[np.argmin(fv)])) if fv.min() < vals[j] else (float(vals[j]), float(GRID[j]))


def run_ff_thresholds(shape, out, reps=None):
    m, n = mn(shape)
    reps = reps or FF_SHAPES[shape]
    rng = np.random.default_rng(np.random.SeedSequence([SEED_TAG, 3, list(FF_SHAPES).index(shape)]))
    stats = {f: [] for f in FF_FRACTIONS}
    t0 = time.time()
    k = len(SPIKES)
    for t in range(reps):
        U = np.linalg.qr(rng.standard_normal((m, k)))[0]
        V = np.linalg.qr(rng.standard_normal((n, k)))[0]
        s = np.linalg.svd((U * SPIKES) @ V.T + rng.standard_normal((m, n)) / np.sqrt(n), compute_uv=False)
        for f in FF_FRACTIONS:
            stats[f].append(ff_ks(s, m, n, f)[0])
        print(f"{shape} sim {t + 1}/{reps}", flush=True)
    res = dict(amendment="A11.3", shape=shape, reps=reps, seed=f"SeedSequence([{SEED_TAG}, 3, {list(FF_SHAPES).index(shape)}])",
               spikes=SPIKES.tolist(), code_commit=_commit(), runtime_s=round(time.time() - t0, 1),
               thresholds={str(f): dict(q99=float(np.quantile(v, 0.99)), q99_ci95=quantile_ci(np.array(v)),
                                        median=float(np.median(v))) for f, v in stats.items()})
    p = out / f"a11_ff_thresholds_{shape}.json"
    outputs.refuse_existing(out, [p.name])
    p.write_text(json.dumps(res, indent=1))
    print(f"wrote {p}")


def run_ff_real(model, out, src_dir, committed=None):
    committed = Path(committed or COMMITTED)
    res = dict(amendment="A11.3", model=model, code_commit=_commit(), matrices={}, pass_counts={})
    th = {}
    for rev in ("step72000", "step143000"):
        for k, (t, shape, s) in spectra(model, rev, src_dir).items():
            if shape not in th:
                p = committed / f"a11_ff_thresholds_{shape}.json"
                if not p.exists():
                    raise SystemExit(f"no committed {p.name}: run ff-thresholds and commit it first")
                th[shape] = json.loads(p.read_text())["thresholds"]
            m, n = mn(shape)
            row = dict(type=t, shape=shape)
            for f in FF_FRACTIONS:
                ks, ratio = ff_ks(s, m, n, f)
                row[str(f)] = dict(ks=ks, sigma_ratio=ratio, threshold=th[shape][str(f)]["q99"],
                                   passes=bool(ks <= th[shape][str(f)]["q99"]))
            res["matrices"][f"{rev}/{k}"] = row
    for f in FF_FRACTIONS:
        res["pass_counts"][str(f)] = {t: sum(r[str(f)]["passes"] for r in res["matrices"].values() if r["type"] == t)
                                      for t in TYPES}
    p = out / f"a11_ff_{model}.json"
    outputs.refuse_existing(out, [p.name])
    p.write_text(json.dumps(res))
    print(res["pass_counts"], f"wrote {p}")


# ---------- A15: ECDF curves and fixed-fraction statistic on re-simulated controls ----------

DESC_REPS = 10  # A15.1: the first 10 replicates of each cell
DESC_RTOL = 1e-6  # A15.1 identity check: relative tolerance on KS values and sigma ratio
DESC_EXACT = ("n_bulk", "r_tw99", "r_at_best", "pass_a", "pass_a_best", "pass_b")
DESC_CLOSE = ("bulk_ks", "best_ks", "sigma_ratio")


def curve_summary(c):
    """A15.2 per-matrix summary of an ecdf_curves() result (bulk curve), locations in units of lambda_plus."""
    x, b = np.asarray(c["x"]), np.asarray(c["bulk"])
    ip, im = int(np.nanargmax(b)), int(np.nanargmin(b))
    return dict(max_pos=float(b[ip]), max_pos_at=float(x[ip] / c["lambda_plus"]), max_neg=float(b[im]),
                max_neg_at=float(x[im] / c["lambda_plus"]), sup=float(np.nanmax(np.abs(b))),
                excluded_fraction=c["excluded_fraction"], sigma_ratio=c["sigma_ratio"])


def identity_mismatches(rec, committed_rec, rtol=DESC_RTOL):
    """A15.1: fields where a re-simulated replicate disagrees with its committed A11.1 record."""
    bad = [k for k in DESC_EXACT if rec[k] != committed_rec[k]]
    bad += [k for k in DESC_CLOSE if abs(rec[k] - committed_rec[k]) > rtol * abs(committed_rec[k])]
    return bad


def run_control_desc(index, out, reps=DESC_REPS, committed=None, log=print):
    """A15: re-simulate replicates 0..reps-1 of an A11.1 cell, check them against the committed record,
    then compute ECDF - MP curves (sigma_hat and best-case sigma) and the A11.3 statistic."""
    committed = Path(committed or COMMITTED)
    cell = cells()[index]
    shape = cell["shape"]
    m, n = mn(shape)
    beta = m / n
    src = committed / f"a11_control_cell{index:02d}.json"
    if not src.exists():
        raise SystemExit(f"no committed {src.name}: A15 re-simulates committed A11.1 cells only")
    ref = json.loads(src.read_text())
    ffp = committed / f"a11_ff_thresholds_{shape}.json"
    if not ffp.exists():
        raise SystemExit(f"no committed {ffp.name}")
    ffth = json.loads(ffp.read_text())["thresholds"]
    th = ref["thresholds"]
    r = ref["rank"]
    xh = load_xhat(shape, committed) if cell["family"] == "S2" else None
    name = f"a11_control_desc_cell{index:02d}"
    final, partial = out / f"{name}.json", out / f"{name}.partial.json"
    outputs.refuse_existing(out, [final.name])
    done = json.loads(partial.read_text())["replicates"] if partial.exists() else []
    t0 = time.time()
    for j in range(len(done), reps):
        rng = rng_for(index, j)
        x = strengths(cell["family"], r, beta, rng, xh)
        rec, s = matrix_record(control_matrix(m, n, x, rng), th)
        bad = identity_mismatches(rec, ref["matrices"][j])
        row = dict(rep=j, identity_ok=not bad, mismatched=bad, bulk_ks=rec["bulk_ks"], best_ks=rec["best_ks"])
        if not bad:
            hat, best = ecdf_curves(s, m, n, 1.0), ecdf_curves(s, m, n, rec["sigma_ratio"])
            row.update(sigma_hat=curve_summary(hat), best_case=curve_summary(best), curves=dict(sigma_hat=hat, best_case=best))
            row["ff"] = {}
            for f in FF_FRACTIONS:
                ks, ratio = ff_ks(s, m, n, f)
                t = ffth[str(f)]["q99"]
                row["ff"][str(f)] = dict(ks=ks, sigma_ratio=ratio, threshold=t, passes=bool(ks <= t))
        done.append(row)
        partial.write_text(json.dumps(dict(cell=cell, replicates=done)))
        log(f"cell {index:02d} {shape} {cell['level']} {cell['family']} rep {j} | identity "
            f"{'ok' if not bad else 'MISMATCH ' + ','.join(bad)}"
            + ("" if bad else f" | sup {row['sigma_hat']['sup']:.4f} (best {row['best_case']['sup']:.4f}) | ff pass "
               + "".join("P" if row["ff"][str(f)]["passes"] else "F" for f in FF_FRACTIONS)))
    ok = [d for d in done if d["identity_ok"]]
    rep = sorted(ok, key=lambda d: d["bulk_ks"])[len(ok) // 2]["rep"] if ok else None  # median bulk KS, as A11.2
    for d in done:  # full curves kept for the representative replicate only
        if d["rep"] != rep:
            d.pop("curves", None)
    res = dict(amendment="A15", cell=cell, m=m, n=n, rank=r, reps=reps, seed=f"SeedSequence([{SEED_TAG}, {index}, rep])",
               n_identity_ok=len(ok), representative_rep=rep,
               ff_pass_counts={str(f): sum(d["ff"][str(f)]["passes"] for d in ok) for f in FF_FRACTIONS},
               code_commit=_commit(), host=socket.gethostname(), threads=thread_settings(),
               finished=datetime.now().isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
               replicates=done)
    final.write_text(json.dumps(res))
    partial.unlink(missing_ok=True)
    log(f"identity ok {len(ok)}/{reps}; representative rep {rep}; ff passes {res['ff_pass_counts']}; wrote {final}")
    return res


def _commit():
    import os
    return os.environ.get("RMT_COMMIT")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("xhat", "ecdf"):
        q = sub.add_parser(name)
        q.add_argument("--model", required=True, choices=["160m", "1b", "12b"])
        q.add_argument("--src-dir", help="folder with ext_*_full.json (default: the output folder)")
        outputs.add_out_dir(q)
    q = sub.add_parser("control")
    q.add_argument("--cell", type=int, required=True, choices=range(36))
    outputs.add_out_dir(q)
    q = sub.add_parser("control-summary")
    q.add_argument("--in-dir", required=True)
    outputs.add_out_dir(q)
    q = sub.add_parser("control-secondary")
    q.add_argument("--in-dir", required=True)
    outputs.add_out_dir(q)
    q = sub.add_parser("control-desc")
    q.add_argument("--cell", type=int, required=True, choices=range(36))
    q.add_argument("--reps", type=int, default=DESC_REPS)
    outputs.add_out_dir(q)
    q = sub.add_parser("ff-thresholds")
    q.add_argument("--shape", required=True, choices=list(FF_SHAPES))
    outputs.add_out_dir(q)
    q = sub.add_parser("ff-real")
    q.add_argument("--model", required=True, choices=["160m", "1b", "1.4b", "6.9b", "12b"])
    q.add_argument("--src-dir")
    outputs.add_out_dir(q)
    a = p.parse_args(argv)
    out = outputs.out_dir(a.out_dir)
    src = Path(getattr(a, "src_dir", None) or out)
    print(f"a11 {a.cmd} | output {out} | threads {thread_settings()} | host {socket.gethostname()}", flush=True)
    if a.cmd == "xhat":
        run_xhat(a.model, out, src)
    elif a.cmd == "ecdf":
        run_ecdf(a.model, out, src)
    elif a.cmd == "control":
        run_cell(a.cell, out)
    elif a.cmd == "control-summary":
        print(json.dumps(summarize_control(a.in_dir, out)["outcome"]))
    elif a.cmd == "control-secondary":
        print(control_secondary(a.in_dir, out)["planted_vs_observed"]["caveat"])
    elif a.cmd == "control-desc":
        run_control_desc(a.cell, out, reps=a.reps)
    elif a.cmd == "ff-thresholds":
        run_ff_thresholds(a.shape, out)
    else:
        run_ff_real(a.model, out, src)


if __name__ == "__main__":
    sys.exit(main())

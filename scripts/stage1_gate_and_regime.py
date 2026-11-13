"""Stage 1: step-0 gate (§6) and regime gate (Amendment 1, A1.5) for a Pythia model.

Gate and regime diagnostics only. No cross-checkpoint overlap, persistence
statistic, stability residual, rho_hat between checkpoints, perplexity or
ablation is computed on real weights.

  step-0 gate   every matrix at step0: KS of the full median-normalised
                spectrum to MP and the count above TW99. Pass = KS < 0.02 and 0.
  (a), (b)      every matrix at step72000 and step143000: bulk_ks and bulk_ipr
                (scripts/derive_regime_thresholds.py) against the per-shape
                thresholds for the matrix's shape (load_thresholds, which reads
                every results/synthetic/regime_thresholds*.json).
                Entry excess kurtosis and the TW99 outlier count r are descriptive.
  (c)           per matrix type: union residuals of the (step72000, step143000)
                pair, the headline pair of §5, with r = max of the two TW99
                counts; the step143000 copy's residual entries are pooled across
                layers, standardised, and iid-resampled into noise at that type's
                shape. On that noise, the 90-comparison design of validate_rho.py
                (6 spikes x 5 rho x 3 seeds, parametric Gaussian null,
                top_window = 2). Pass = coverage >= 82/90. Only synthetic pairs
                are compared; the residuals supply entries, nothing else.
                With --skip-c-if-ab-fail (Amendment 2), (c) is skipped for a
                type when no matrix of that type passes (a)+(b) at both
                checkpoints, since (c) cannot change the outcome; the skip is
                recorded in the output.

Matrices and loading: scripts/pythia.py. Weights come from the local Hugging Face
cache (scripts/download_checkpoints.py); nothing is downloaded.

Outputs: the full record (stage1_gate_and_regime[_<model>].json, ignored by git)
and a small summary_<model>.json with the summary table and per-matrix
statistics (tracked). --summarize PATH rewrites the summary from a full record.

Generators: (c) data seed + 1000 * type index, null seed + 10_000 on top of that,
resampling seed + 20_000 on top of that.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis

from derive_regime_thresholds import bulk_ipr, bulk_ks, load_thresholds
from pythia import TYPES, config, load_layer, open_rev, shapes
from rmt.mp import estimate_sigma, ks_vs_mp
from rmt.null import _union_residuals, residual_correlation, simulated_cross_overlap_null
from rmt.overlap import squared_overlaps, windowed_overlap
from rmt.spiked import tw_edge_threshold
from validate_heavy_tail import wilson

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "stage1"

GATE_REV, REGIME_REVS, PAIR = "step0", ["step72000", "step143000"], ("step72000", "step143000")

# coverage design of validate_rho.py
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
RHOS = [0.0, 0.3, 0.5, 0.8, 0.95]
WINDOW, TOP_WINDOW, N_BOTTOM = 2, 2, 40
GATE_KS, PASS_C = 0.02, 82


def spectrum(Y, s=None):
    """(normalised squared singular values, TW99 threshold, TW99 outlier count).

    s: np.linalg.svd(Y, compute_uv=False), if already computed."""
    m, n = Y.shape
    s = np.linalg.svd(Y, compute_uv=False) if s is None else s
    lam = (s / estimate_sigma(s, m, n)) ** 2 / n
    tw = tw_edge_threshold(m, n, 0.99)
    return lam, tw, int(np.sum(lam > tw))


def step0_gate(model, layers, n_heads):
    out = {}
    with open_rev(model, GATE_REV) as f:
        for i in layers:
            for t, Y in load_layer(f, i, n_heads).items():
                m, n = Y.shape
                lam, _, r = spectrum(Y)
                ks = ks_vs_mp(lam, m / n)
                out[f"{t}/{i}"] = dict(type=t, layer=i, shape=f"{m}x{n}", ks=ks, n_above_tw99=r,
                                       passed=bool(ks < GATE_KS and r == 0))
                print(f"step0 {t:<18} layer {i:2d} | KS {ks:.4f} | >TW99 {r:3d} | "
                      f"{'pass' if out[f'{t}/{i}']['passed'] else 'FAIL'}", flush=True)
    return out


def regime_ab(model, layers, n_heads, thresholds):
    out = {}
    for rev in REGIME_REVS:
        out[rev] = {}
        with open_rev(model, rev) as f:
            for i in layers:
                for t, Y in load_layer(f, i, n_heads).items():
                    m, n = Y.shape
                    shape = f"{m}x{n}"
                    th = thresholds[shape]
                    ks, ipr = bulk_ks(Y), bulk_ipr(Y)
                    _, _, r = spectrum(Y)
                    cell = dict(type=t, layer=i, shape=shape, bulk_ks=ks, bulk_ipr=ipr,
                                ks_threshold=th["ks_q99"], ipr_threshold=th["ipr_q99"],
                                pass_a=bool(ks <= th["ks_q99"]), pass_b=bool(ipr <= th["ipr_q99"]),
                                excess_kurtosis=float(kurtosis(Y, axis=None)), r_tw99=r)
                    out[rev][f"{t}/{i}"] = cell
                    print(f"{rev} {t:<18} layer {i:2d} | bulk KS {ks:.4f} ({'pass' if cell['pass_a'] else 'FAIL'})"
                          f" | bulk IPR {ipr:.3f} ({'pass' if cell['pass_b'] else 'FAIL'})"
                          f" | kurt {cell['excess_kurtosis']:7.2f} | r {r}", flush=True)
    return out


def pooled_residuals(model, layers, n_heads, types):
    """{type: standardised step143000 union-residual entries pooled over layers}, per-layer r, shapes."""
    pooled, rs, shape = {t: [] for t in types}, {t: {} for t in types}, {}
    with open_rev(model, PAIR[0]) as fa, open_rev(model, PAIR[1]) as fb:
        for i in layers:
            A, B = load_layer(fa, i, n_heads), load_layer(fb, i, n_heads)
            for t in types:
                r = max(spectrum(A[t])[2], spectrum(B[t])[2])
                _, Rb, _, _ = _union_residuals(A[t], B[t], r)
                pooled[t].append(Rb.ravel())
                rs[t][i] = r
                shape[t] = B[t].shape
    out = {}
    for t in types:
        e = np.concatenate(pooled[t])
        out[t] = (e - e.mean()) / e.std()
    return out, rs, shape


def ab_passes(ab, t, layers):
    """Layers whose matrix of type t passes (a) and (b) at every regime checkpoint."""
    return [i for i in layers if all(ab[rev][f"{t}/{i}"]["pass_a"] and ab[rev][f"{t}/{i}"]["pass_b"]
                                     for rev in REGIME_REVS)]


def calibrate_type(entries, m, n, seeds, null_trials, base_seed):
    """Coverage of the parametric Gaussian null on spikes planted in resampled real-residual noise."""
    def noise(rng):
        return rng.choice(entries, size=(m, n), replace=True) / np.sqrt(n)

    cells = {}
    for seed in seeds:
        data_rng = np.random.default_rng(base_seed + seed)
        null_rng = np.random.default_rng(base_seed + seed + 10_000)
        res_rng = np.random.default_rng(base_seed + seed + 20_000)
        U = np.linalg.qr(data_rng.standard_normal((m, k)))[0]
        V = np.linalg.qr(data_rng.standard_normal((n, k)))[0]
        X = (U * xs) @ V.T
        for rho in RHOS:
            Za = noise(res_rng)
            Zb = rho * Za + np.sqrt(1 - rho ** 2) * noise(res_rng)
            Ya, Yb = X + Za, X + Zb
            rho_hat = residual_correlation(Ya, Yb, r=k)
            Ua = np.linalg.svd(Ya, full_matrices=False)[0]
            Ub = np.linalg.svd(Yb, full_matrices=False)[0]
            O = squared_overlaps(Ua, Ub)
            obs = np.array([windowed_overlap(O, i, TOP_WINDOW) for i in range(k)])
            _, lo, hi, _, _ = simulated_cross_overlap_null(
                xs, xs, m, n, rho_hat, trials=null_trials, rng=null_rng,
                window=WINDOW, n_bottom=N_BOTTOM, top_window=TOP_WINDOW)
            side = np.where(obs < lo, -1, np.where(obs > hi, 1, 0))
            cells[f"{seed}/{rho}"] = dict(rho_hat=rho_hat, obs=obs.tolist(), null_lo=lo.tolist(),
                                          null_hi=hi.tolist(), side=side.tolist())
            print(f"    seed {seed} rho {rho:.2f} | rho_hat {rho_hat:.4f} | side {side}", flush=True)
    sides = np.array([c["side"] for c in cells.values()])
    hits, total = int((sides == 0).sum()), sides.size
    return dict(coverage_hits=hits, coverage_total=total, coverage_wilson95=wilson(hits, total),
                n_below_band=int((sides < 0).sum()), n_above_band=int((sides > 0).sum()),
                passed=bool(hits >= PASS_C * total / 90), cells=cells)


def regime_c(model, layers, n_heads, seeds, null_trials, skip=()):
    out = {}
    for t in skip:
        out[t] = dict(skipped=True, reason="(a)+(b) fail every matrix of this type at "
                      + " and ".join(REGIME_REVS) + "; (c) cannot change the outcome")
        print(f"(c) {t}: skipped, {out[t]['reason']}", flush=True)
    run = [t for t in TYPES if t not in skip]
    if not run:
        yield out
        return
    entries, rs, shape = pooled_residuals(model, layers, n_heads, run)
    for t in run:
        j = TYPES.index(t)
        m, n = shape[t]
        e = entries[t]
        print(f"(c) {t}: {e.size} pooled entries from layers {layers}, r per layer {rs[t]},"
              f" excess kurtosis {kurtosis(e):.2f}", flush=True)
        tc = time.time()
        res = calibrate_type(e, m, n, seeds, null_trials, base_seed=1000 * j)
        res.update(shape=f"{m}x{n}", n_entries=int(e.size), entries_excess_kurtosis=float(kurtosis(e)),
                   r_per_layer=rs[t], runtime_s=time.time() - tc)
        out[t] = res
        lo, hi = res["coverage_wilson95"]
        print(f"(c) {t}: coverage {res['coverage_hits']}/{res['coverage_total']}"
              f" Wilson95 [{lo:.3f}, {hi:.3f}] below {res['n_below_band']} above {res['n_above_band']}"
              f" -> {'pass' if res['passed'] else 'FAIL'} ({res['runtime_s']:.0f}s)", flush=True)
        yield out


def summary_table(gate, ab, c, layers):
    n = len(layers)
    print(f"\nsummary (pass counts out of {n} layers; (c) is one test per type at step143000)")
    print(f"{'type':<18} {'checkpoint':<11} {'step-0 gate':>11} {'(a) KS':>7} {'(b) IPR':>8}"
          f" {'(a)+(b)':>8} {'(c) coverage':>17}")
    for t in TYPES:
        g = sum(gate[f"{t}/{i}"]["passed"] for i in layers)
        print(f"{t:<18} {GATE_REV:<11} {f'{g}/{n}':>11}")
        for rev in REGIME_REVS:
            cells = [ab[rev][f"{t}/{i}"] for i in layers]
            a, b = sum(x["pass_a"] for x in cells), sum(x["pass_b"] for x in cells)
            both = sum(x["pass_a"] and x["pass_b"] for x in cells)
            cc = ""
            if rev == PAIR[1] and t in c:
                cc = ("skipped" if c[t].get("skipped") else
                      f"{c[t]['coverage_hits']}/{c[t]['coverage_total']} {'pass' if c[t]['passed'] else 'FAIL'}")
            print(f"{'':<18} {rev:<11} {'':>11} {f'{a}/{n}':>7} {f'{b}/{n}':>8} {f'{both}/{n}':>8} {cc:>17}")


def summarize(full):
    """Small summary of a full record: pass counts per type and checkpoint, per-matrix statistics, (c) without cells."""
    st, gate, ab, c = full["settings"], full["step0_gate"], full["regime_ab"], full.get("regime_c", {})
    layers = st["layers"]
    table = {}
    for t in TYPES:
        row = {GATE_REV: dict(gate_pass=sum(gate[f"{t}/{i}"]["passed"] for i in layers))}
        for rev in REGIME_REVS:
            cells = [ab[rev][f"{t}/{i}"] for i in layers]
            row[rev] = dict(pass_a=sum(x["pass_a"] for x in cells), pass_b=sum(x["pass_b"] for x in cells),
                            pass_ab=sum(x["pass_a"] and x["pass_b"] for x in cells))
        table[t] = row
    keep = ["bulk_ks", "bulk_ipr", "pass_a", "pass_b", "excess_kurtosis", "r_tw99"]
    matrices = {key: dict(type=g["type"], layer=g["layer"], shape=g["shape"],
                          step0=dict(ks=g["ks"], n_above_tw99=g["n_above_tw99"], passed=g["passed"]),
                          **{rev: {f: ab[rev][key][f] for f in keep} for rev in REGIME_REVS})
                for key, g in gate.items()}
    regime_c = {t: {f: v for f, v in res.items() if f != "cells"} for t, res in c.items()}
    settings = {f: v for f, v in st.items() if f != "thresholds"}
    return dict(settings=settings, thresholds=st["thresholds"], n_layers=len(layers), table=table,
                regime_c=regime_c, matrices=matrices)


def write_summary(full, path):
    with open(path, "w") as f:
        json.dump(summarize(full), f, indent=1)
    print(f"summary JSON written to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="160m", help="Pythia size, e.g. 70m, 160m, 410m (default 160m)")
    p.add_argument("--layers", type=int, nargs="+", help="default: every layer")
    p.add_argument("--null-trials", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--skip-c-if-ab-fail", action="store_true",
                   help="skip (c) for a type when no matrix of it passes (a)+(b) at both checkpoints")
    p.add_argument("--out", help="full record (default results/stage1/stage1_gate_and_regime[_<model>].json)")
    p.add_argument("--summary-out", help="summary JSON (default results/stage1/summary_<model>.json)")
    p.add_argument("--summarize", metavar="PATH", help="write the summary JSON of an existing full record and exit")
    args = p.parse_args()
    summary_path = Path(args.summary_out or OUT_DIR / f"summary_{args.model}.json")

    if args.summarize:
        with open(args.summarize) as f:
            full = json.load(f)
        write_summary(full, summary_path)
        return

    t0 = time.time()
    cfg = config(args.model)
    n_heads = cfg["num_attention_heads"]
    layers = args.layers if args.layers is not None else list(range(cfg["num_hidden_layers"]))
    thresholds = load_thresholds(shapes(cfg))
    print(f"model pythia-{args.model}, layers {layers}, null trials {args.null_trials}, seeds {args.seeds},"
          f" top window {TOP_WINDOW}")
    suffix = "" if args.model == "160m" else f"_{args.model}"
    out_path = Path(args.out or OUT_DIR / f"stage1_gate_and_regime{suffix}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(repo=f"EleutherAI/pythia-{args.model}", layers=layers, null_trials=args.null_trials, seeds=args.seeds,
                    gate_rev=GATE_REV, regime_revs=REGIME_REVS, residual_pair=PAIR, x=xs.tolist(), rhos=RHOS,
                    window=WINDOW, top_window=TOP_WINDOW, n_bottom=N_BOTTOM, gate_ks=GATE_KS, pass_c=PASS_C,
                    skip_c_if_ab_fail=args.skip_c_if_ab_fail, thresholds=thresholds)

    def save(**parts):
        # saved after every part so a long run can be interrupted
        with open(out_path, "w") as f:
            json.dump(dict(settings=settings, **parts), f, indent=2)

    gate = step0_gate(args.model, layers, n_heads)
    save(step0_gate=gate)
    ab = regime_ab(args.model, layers, n_heads, thresholds)
    save(step0_gate=gate, regime_ab=ab)
    skip = [t for t in TYPES if not ab_passes(ab, t, layers)] if args.skip_c_if_ab_fail else []
    c = {}
    for c in regime_c(args.model, layers, n_heads, args.seeds, args.null_trials, skip):
        save(step0_gate=gate, regime_ab=ab, regime_c=c)

    summary_table(gate, ab, c, layers)
    write_summary(dict(settings=settings, step0_gate=gate, regime_ab=ab, regime_c=c), summary_path)
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

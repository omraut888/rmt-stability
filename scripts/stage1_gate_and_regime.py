"""Stage 1: step-0 gate (§6) and regime gate (Amendment 1, A1.5) for Pythia-160M.

Gate and regime diagnostics only. No cross-checkpoint overlap, persistence
statistic, stability residual, rho_hat between checkpoints, perplexity or
ablation is computed on real weights.

  step-0 gate   every matrix at step0: KS of the full median-normalised
                spectrum to MP and the count above TW99. Pass = KS < 0.02 and 0.
  (a), (b)      every matrix at step72000 and step143000: bulk_ks and bulk_ipr
                (scripts/derive_regime_thresholds.py) against the per-shape
                thresholds in results/synthetic/regime_thresholds.json. Entry
                excess kurtosis and the TW99 outlier count r are descriptive.
  (c)           per matrix type: union residuals of the (step72000, step143000)
                pair, the headline pair of §5, with r = max of the two TW99
                counts; the step143000 copy's residual entries are pooled across
                layers, standardised, and iid-resampled into noise at that type's
                shape. On that noise, the 90-comparison design of validate_rho.py
                (6 spikes x 5 rho x 3 seeds, parametric Gaussian null,
                top_window = 2). Pass = coverage >= 82/90. Only synthetic pairs
                are compared; the residuals supply entries, nothing else.

Matrices (oriented m <= n): Q, K, V split per head from query_key_value as in
transformers' GPTNeoXAttention (heads x 3 * head_size, then thirds), attention.dense,
mlp.dense_h_to_4h, mlp.dense_4h_to_h. Weights come from the local Hugging Face
cache (scripts/download_checkpoints.py); nothing is downloaded.

Generators: (c) data seed + 1000 * type index, null seed + 10_000 on top of that,
resampling seed + 20_000 on top of that.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open
from scipy.stats import kurtosis

from derive_regime_thresholds import bulk_ipr, bulk_ks
from rmt.mp import estimate_sigma, ks_vs_mp, orient
from rmt.null import _union_residuals, residual_correlation, simulated_cross_overlap_null
from rmt.overlap import squared_overlaps, windowed_overlap
from rmt.spiked import tw_edge_threshold
from validate_heavy_tail import wilson

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "stage1"
THRESHOLDS = ROOT / "results" / "synthetic" / "regime_thresholds.json"

REPO = "EleutherAI/pythia-160m"
N_LAYERS, N_HEADS = 12, 12
GATE_REV, REGIME_REVS, PAIR = "step0", ["step72000", "step143000"], ("step72000", "step143000")
TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]

# coverage design of validate_rho.py
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
RHOS = [0.0, 0.3, 0.5, 0.8, 0.95]
WINDOW, TOP_WINDOW, N_BOTTOM = 2, 2, 40
GATE_KS, PASS_C = 0.02, 82


def load_layer(f, i):
    """{type: oriented float64 matrix} for layer i of an open safetensors file."""
    pre = f"gpt_neox.layers.{i}."
    qkv = f.get_tensor(pre + "attention.query_key_value.weight").astype(np.float64)
    hidden = qkv.shape[1]
    per_head = qkv.reshape(N_HEADS, 3, hidden // N_HEADS, hidden)  # heads x (q, k, v) x head_size x in
    mats = {t: per_head[:, j].reshape(hidden, hidden) for j, t in enumerate("QKV")}
    for t in TYPES[3:]:
        mats[t] = f.get_tensor(pre + t + ".weight").astype(np.float64)
    return {t: orient(W)[0] for t, W in mats.items()}


def open_rev(rev):
    path = try_to_load_from_cache(REPO, "model.safetensors", revision=rev)
    if not isinstance(path, str):
        raise FileNotFoundError(f"{REPO}@{rev} not in the local cache; run scripts/download_checkpoints.py")
    return safe_open(path, "np")


def spectrum(Y):
    """(normalised squared singular values, TW99 threshold, TW99 outlier count)."""
    m, n = Y.shape
    s = np.linalg.svd(Y, compute_uv=False)
    lam = (s / estimate_sigma(s, m, n)) ** 2 / n
    tw = tw_edge_threshold(m, n, 0.99)
    return lam, tw, int(np.sum(lam > tw))


def step0_gate(layers):
    out = {}
    with open_rev(GATE_REV) as f:
        for i in layers:
            for t, Y in load_layer(f, i).items():
                m, n = Y.shape
                lam, _, r = spectrum(Y)
                ks = ks_vs_mp(lam, m / n)
                out[f"{t}/{i}"] = dict(type=t, layer=i, shape=f"{m}x{n}", ks=ks, n_above_tw99=r,
                                       passed=bool(ks < GATE_KS and r == 0))
                print(f"step0 {t:<18} layer {i:2d} | KS {ks:.4f} | >TW99 {r:3d} | "
                      f"{'pass' if out[f'{t}/{i}']['passed'] else 'FAIL'}", flush=True)
    return out


def regime_ab(layers, thresholds):
    out = {}
    for rev in REGIME_REVS:
        out[rev] = {}
        with open_rev(rev) as f:
            for i in layers:
                for t, Y in load_layer(f, i).items():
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


def pooled_residuals(layers):
    """{type: standardised step143000 union-residual entries pooled over layers, plus per-layer r}."""
    pooled, rs = {t: [] for t in TYPES}, {t: {} for t in TYPES}
    with open_rev(PAIR[0]) as fa, open_rev(PAIR[1]) as fb:
        for i in layers:
            A, B = load_layer(fa, i), load_layer(fb, i)
            for t in TYPES:
                r = max(spectrum(A[t])[2], spectrum(B[t])[2])
                _, Rb, _, _ = _union_residuals(A[t], B[t], r)
                pooled[t].append(Rb.ravel())
                rs[t][i] = r
    out = {}
    for t in TYPES:
        e = np.concatenate(pooled[t])
        out[t] = (e - e.mean()) / e.std()
    return out, rs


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


def regime_c(layers, seeds, null_trials):
    entries, rs = pooled_residuals(layers)
    out = {}
    for j, t in enumerate(TYPES):
        m, n = (768, 3072) if t.startswith("mlp") else (768, 768)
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
                cc = f"{c[t]['coverage_hits']}/{c[t]['coverage_total']} {'pass' if c[t]['passed'] else 'FAIL'}"
            print(f"{'':<18} {rev:<11} {'':>11} {f'{a}/{n}':>7} {f'{b}/{n}':>8} {f'{both}/{n}':>8} {cc:>17}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", type=int, nargs="+", default=list(range(N_LAYERS)))
    p.add_argument("--null-trials", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default=str(OUT_DIR / "stage1_gate_and_regime.json"))
    args = p.parse_args()

    t0 = time.time()
    with open(THRESHOLDS) as f:
        thresholds = json.load(f)["thresholds"]
    print(f"layers {args.layers}, null trials {args.null_trials}, seeds {args.seeds}, top window {TOP_WINDOW}")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(repo=REPO, layers=args.layers, null_trials=args.null_trials, seeds=args.seeds,
                    gate_rev=GATE_REV, regime_revs=REGIME_REVS, residual_pair=PAIR, x=xs.tolist(), rhos=RHOS,
                    window=WINDOW, top_window=TOP_WINDOW, n_bottom=N_BOTTOM, gate_ks=GATE_KS, pass_c=PASS_C,
                    thresholds=thresholds)

    def save(**parts):
        # saved after every part so a long run can be interrupted
        with open(out_path, "w") as f:
            json.dump(dict(settings=settings, **parts), f, indent=2)

    gate = step0_gate(args.layers)
    save(step0_gate=gate)
    ab = regime_ab(args.layers, thresholds)
    save(step0_gate=gate, regime_ab=ab)
    c = {}
    for c in regime_c(args.layers, args.seeds, args.null_trials):
        save(step0_gate=gate, regime_ab=ab, regime_c=c)

    summary_table(gate, ab, c, args.layers)
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

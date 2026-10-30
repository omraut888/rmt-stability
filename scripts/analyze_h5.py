"""H5 analysis, exactly as registered in PREREGISTRATION.md, Amendment 4 (A4.4, A4.5).

Reads results/h5/<model>/<checkpoint>/ from scripts/run_h5.py. Per unit (one
matrix type in one layer, 100% dose): per-window NLL averaged over the 3 draws,
Δ_X(w) = NLL_X(w) - NLL_unmodified(w), D(w) = Δ_bulk(w) - Δ_subspace(w), and a
one-sided paired bootstrap for D > 0 (10,000 resamples of the 200 windows, the
same indices for every intervention, p = (1 + #{mean D <= 0}) / 10,001).
Benjamini–Hochberg across the model's units at q = 0.01.

Order of the report, per model:
  1. Step-0 sanity check: passes if a majority of units show no significant
     D > 0. If it fails, or step0 is incomplete, everything at step143000 for
     that model is withheld, unless --override-sanity REASON is given
     (debugging only; logged to results/h5/override_log.jsonl, and every
     verdict printed under it is marked invalid).
  2. H5 criterion at step143000: D > 0 significant in at least half the units.
  3. Descriptive: relative perplexity increase exp(mean_w Δ_X) - 1 for the
     three interventions, with the spread over draws, and D_iso = Δ_bulk -
     Δ_isotropic with a 95% percentile bootstrap interval. No significance.
Then the kill rule across sizes: H5 fails if fewer than 2 of 3 sizes meet the
criterion. If 410M is not evaluated (its step0 and step143000 runs complete)
by November 22, 2026, H5 is decided on 70M and 160M, which must both meet it,
and a later 410M result is reported as a replication.
Finally the secondary per-type dose-response, where present: effect sizes, D
and D_iso with 95% intervals, no significance.

Amendment 5 (A5.2, A5.5) changes only how the per-model outcomes combine: 410M
is a descriptive replication, H5 is decided on 70M and 160M alone and must be
met in both, and a model whose step-0 check failed cannot count as meeting it.
`verdict` applies that rule; `verdict_a4_5` keeps the A4.5 rule for reference.
No statistic, test or threshold differs between the two. Both decision models
(70M, 160M) are always analysed, so the verdict never rests on a partial run.

Output: printed report and results/h5/analysis_<model>.json, one per model
analysed. Each holds that model's results and the cross-size verdict, whose
inputs list both decision models' step-0 counts and step143000 outcomes.
"""
import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H5_ROOT = ROOT / "results" / "h5"
TYPES = ["Q", "K", "V", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
INTERVENTIONS = ("bulk", "subspace", "isotropic")
MODELS = ["70m", "160m", "410m"]
REGISTERED_LAYERS = {"70m": 6, "160m": 12, "410m": 24}
DRAWS = 3
DOSES = [0.1, 0.25, 0.5, 1.0]
N_BOOT = 10_000
Q = 0.01
BOOT_SEED = 0
DEADLINE = date(2026, 11, 22)


# --- statistics -------------------------------------------------------------------------------------------

def boot_index(n_windows, n_boot=N_BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n_windows, size=(n_boot, n_windows))


def p_one_sided(D, idx):
    """p for mean D > 0: (1 + #{resamples with mean D <= 0}) / (n_boot + 1)."""
    means = D[idx].mean(axis=1)
    return float((1 + np.sum(means <= 0)) / (len(idx) + 1))


def interval95(D, idx):
    lo, hi = np.percentile(D[idx].mean(axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def bh_reject(p, q=Q):
    """Benjamini–Hochberg step-up: boolean rejections at level q."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p, kind="stable")
    below = p[order] <= q * np.arange(1, n + 1) / n
    reject = np.zeros(n, bool)
    if below.any():
        reject[order[: np.nonzero(below)[0].max() + 1]] = True
    return reject


def meets_criterion(n_sig, n_units):
    """H5 per model: D > 0 significant after BH in at least half of the units."""
    return 2 * n_sig >= n_units


def sanity_passes(n_sig, n_units):
    """Step-0 check: a majority of units show no significant D > 0."""
    return 2 * (n_units - n_sig) > n_units


def rel_increase(delta):
    return float(np.expm1(np.mean(delta)))


def cross_size_verdict(meets, done_410m, today):
    """The kill rule with the November 22 rule for 410M.

    meets: {model: True / False / None (not evaluated, or withheld)}.
    done_410m: date both 410M runs were complete, or None.
    Returns (verdict, explanation); verdict is "holds", "fails" or "pending".
    """
    a, b, c = meets.get("70m"), meets.get("160m"), meets.get("410m")
    if a is None or b is None:
        return "pending", "70M and 160M must both be evaluated"
    in_time = c is not None and done_410m is not None and done_410m <= DEADLINE
    if in_time:
        n = a + b + c
        return ("holds" if n >= 2 else "fails"), f"{n} of 3 sizes meet the criterion"
    if today <= DEADLINE:
        if a and b:
            return "holds", "70M and 160M both meet the criterion: at least 2 of 3 whatever 410M shows"
        if not a and not b:
            return "fails", "70M and 160M both miss the criterion: at most 1 of 3 whatever 410M shows"
        return "pending", f"70M and 160M split; 410M decides if evaluated by {DEADLINE}, else H5 fails"
    note = "" if c is None else "; 410M arrived after the deadline and is a replication only"
    return ("holds" if a and b else "fails"), f"410M not evaluated by {DEADLINE}: decided on 70M and 160M{note}"


A5_MODELS = ("70m", "160m")


def a5_outcome(res):
    """One decision model's outcome under A5.2: meets, not met, withheld or not evaluated."""
    if "sanity" not in res:
        return "not evaluated (step0 run " + res.get("step0_status", "not run") + ")"
    if not res["sanity"]["passed"]:
        return "withheld: step-0 check failed"
    trained = res.get("step143000")
    if not isinstance(trained, dict):
        return "not evaluated (step143000 run " + res.get("step143000_status", "not run") + ")"
    return "meets" if trained["meets"] else "not met"


def amendment5_verdict(models_res, invalid=False):
    """Cross-size verdict under A5.2 and A5.5.

    H5 is decided on 70M and 160M and must be met in both; 410M is a replication
    only. A model withheld after a failed step-0 check cannot count as meeting
    the criterion (A5.2), so it decides "fails" just as "not met" does.
    """
    inputs = {}
    for m in A5_MODELS:
        res = models_res.get(m, {})
        s0 = res.get("sanity")
        trained = res.get("step143000")
        inputs[m] = dict(
            step0_n_significant=s0["n_significant"] if s0 else None,
            step0_n_units=s0["n_units"] if s0 else None,
            step0_check="passed" if s0 and s0["passed"] else "failed" if s0 else "not run",
            step143000_n_significant=trained["n_significant"] if isinstance(trained, dict) else None,
            step143000_n_units=trained["n_units"] if isinstance(trained, dict) else None,
            outcome=a5_outcome(res))
    out = [inputs[m]["outcome"] for m in A5_MODELS]
    missing = [m for m, o in zip(A5_MODELS, out) if o not in ("meets", "not met") and not o.startswith("withheld")]
    failing = [m for m, o in zip(A5_MODELS, out) if o == "not met" or o.startswith("withheld")]
    if failing:
        verdict = "fails"
        why = ("decided on 70M and 160M, which must both meet the criterion (A5.2, A5.5); not met: "
               + ", ".join(f"{m} ({inputs[m]['outcome']})" for m in failing))
    elif missing:
        verdict, why = "pending", "not yet evaluated: " + ", ".join(missing)
    else:
        verdict, why = "holds", "70M and 160M both meet the criterion (A5.2, A5.5)"
    return dict(verdict=verdict, explanation=why, rule="PREREGISTRATION.md A5.2, A5.5", inputs=inputs,
                replication_only=["410m"], invalid=invalid)


# --- loading ----------------------------------------------------------------------------------------------

def unit_files(out, t, layer):
    return {(x, j): out / "unit" / f"{t}.L{layer:02d}" / f"{x}.d100.draw{j}.npy"
            for x in INTERVENTIONS for j in range(DRAWS)}


def eval_times(out):
    path = out / "evals.jsonl"
    if not path.exists():
        return []
    return [datetime.fromisoformat(json.loads(line)["time"]) for line in path.read_text().splitlines() if line]


def load_run(root, model, ckpt):
    """Primary outputs of one run, or {"status": ...} if it is missing, restricted or incomplete."""
    out = root / model / ckpt
    mpath = out / "manifest.json"
    if not mpath.exists():
        return dict(status="not run")
    man = json.loads(mpath.read_text())
    d = man["design"]
    if d.get("restricted") or d["draws"] != DRAWS or d["n_layers"] != REGISTERED_LAYERS[model]:
        return dict(status="not the registered design (restricted or wrong size)")
    n_layers = REGISTERED_LAYERS[model]
    files = [out / "baseline.npy"] + [f for t in TYPES for layer in range(n_layers)
                                      for f in unit_files(out, t, layer).values()]
    missing = sum(not f.exists() for f in files)
    if missing:
        return dict(status=f"incomplete ({len(files) - missing} of {len(files)} evals)")
    base = np.load(out / "baseline.npy")
    units = {}
    for t in TYPES:
        for layer in range(n_layers):
            fs = unit_files(out, t, layer)
            units[t, layer] = {x: np.stack([np.load(fs[x, j]) for j in range(DRAWS)]) for x in INTERVENTIONS}
    times = eval_times(out)
    return dict(status="complete", base=base, units=units, out=out, device=man["device"],
                done=max(times).date() if times else None)


def unit_stats(base, arrs, idx):
    """Per-unit statistics from the baseline and {intervention: draws x windows} NLL."""
    delta = {x: arrs[x].mean(axis=0) - base for x in INTERVENTIONS}
    D = delta["bulk"] - delta["subspace"]
    D_iso = delta["bulk"] - delta["isotropic"]
    effect = {x: dict(rel_increase=rel_increase(delta[x]),
                      draws=[rel_increase(arrs[x][j] - base) for j in range(len(arrs[x]))])
              for x in INTERVENTIONS}
    return dict(D_mean=float(D.mean()), p=p_one_sided(D, idx), D_iso_mean=float(D_iso.mean()),
                D_iso_ci95=interval95(D_iso, idx), effect=effect)


def units_with_bh(run):
    """Per-unit stats plus BH at q = 0.01 across the run's units."""
    idx = boot_index(len(run["base"]))
    keys = sorted(run["units"], key=lambda k: (TYPES.index(k[0]), k[1]))
    stats = {k: unit_stats(run["base"], run["units"][k], idx) for k in keys}
    reject = bh_reject([stats[k]["p"] for k in keys])
    for k, rj in zip(keys, reject):
        stats[k]["significant"] = bool(rj)
    return stats, int(reject.sum()), len(keys)


def load_secondary(root, model, ckpt):
    """{(type, dose): {intervention: draws x windows}} for the complete cells of the dose-response."""
    out = root / model / ckpt
    if not (out / "baseline.npy").exists():
        return None, {}
    cells = {}
    for t in TYPES:
        for dose in DOSES:
            fs = {(x, j): out / "type" / t / f"{x}.d{round(dose * 100):03d}.draw{j}.npy"
                  for x in INTERVENTIONS for j in range(DRAWS)}
            if all(f.exists() for f in fs.values()):
                cells[t, dose] = {x: np.stack([np.load(fs[x, j]) for j in range(DRAWS)]) for x in INTERVENTIONS}
    return np.load(out / "baseline.npy"), cells


# --- report -----------------------------------------------------------------------------------------------

def effect_table(stats, label):
    print(f"  descriptive, {label}: median over layers of the relative perplexity increase "
          f"[min, max over layers]; D_iso mean (nats/token)")
    print(f"    {'type':<18} {'bulk':>24} {'subspace':>24} {'isotropic':>24} {'D_iso':>9}")
    for t in TYPES:
        rows = [v for (tt, _), v in stats.items() if tt == t]
        cell = lambda x: (lambda a: f"{np.median(a):+8.2%} [{a.min():+.1%}, {a.max():+.1%}]")(
            np.array([r["effect"][x]["rel_increase"] for r in rows]))
        print(f"    {t:<18} {cell('bulk'):>24} {cell('subspace'):>24} {cell('isotropic'):>24} "
              f"{np.mean([r['D_iso_mean'] for r in rows]):+9.4f}")


def report_secondary(root, model, ckpt, result):
    base, cells = load_secondary(root, model, ckpt)
    if not cells:
        return
    idx = boot_index(len(base))
    print(f"  secondary dose-response, {ckpt} (all layers per type; descriptive; 95% bootstrap intervals)")
    print(f"    {'type':<18} {'dose':>5} {'bulk':>9} {'subspace':>9} {'isotropic':>9} {'D':>27} {'D_iso':>27}")
    rows = {}
    for (t, dose), arrs in cells.items():
        delta = {x: arrs[x].mean(axis=0) - base for x in INTERVENTIONS}
        D, D_iso = delta["bulk"] - delta["subspace"], delta["bulk"] - delta["isotropic"]
        row = dict(effect={x: rel_increase(delta[x]) for x in INTERVENTIONS},
                   D_mean=float(D.mean()), D_ci95=interval95(D, idx),
                   D_iso_mean=float(D_iso.mean()), D_iso_ci95=interval95(D_iso, idx))
        rows[f"{t}/{dose}"] = row
        ci = lambda m, c: f"{m:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]"
        print(f"    {t:<18} {dose:>5.0%} {row['effect']['bulk']:+9.2%} {row['effect']['subspace']:+9.2%} "
              f"{row['effect']['isotropic']:+9.2%} {ci(row['D_mean'], row['D_ci95']):>27} "
              f"{ci(row['D_iso_mean'], row['D_iso_ci95']):>27}")
    result.setdefault("secondary", {})[ckpt] = rows


def jsonable_units(stats):
    return {f"{t}/L{layer:02d}": v for (t, layer), v in stats.items()}


def analyze(root=H5_ROOT, models=MODELS, override=None, today=None):
    today = today or date.today()
    report = dict(time=datetime.now().isoformat(timespec="seconds"), boot_seed=BOOT_SEED, n_boot=N_BOOT, q=Q,
                  override=override, models={})
    if override:
        rec = dict(time=report["time"], reason=override, models=list(models), argv=sys.argv)
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "override_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("!" * 100)
        print(f"SANITY OVERRIDE (debugging only), logged to {root / 'override_log.jsonl'}: {override}")
        print("No verdict printed under this override is a valid H5 result.")
        print("!" * 100)
    meets, done_410m = {}, None
    for model in models:
        res = report["models"][model] = {}
        print(f"\n=== pythia-{model} ===")
        s0 = load_run(root, model, "step0")
        res["step0_status"] = s0["status"]
        sanity = None
        if s0["status"] == "complete":
            stats0, n_sig0, n0 = units_with_bh(s0)
            sanity = sanity_passes(n_sig0, n0)
            res["sanity"] = dict(n_significant=n_sig0, n_units=n0, passed=sanity, units=jsonable_units(stats0))
            print(f"1. step-0 sanity check: D > 0 significant (BH q = {Q}) in {n_sig0} of {n0} units -> "
                  f"{'PASS' if sanity else 'FAIL: debug the pipeline before interpreting any trained result'}")
            effect_table(stats0, "step0")
            report_secondary(root, model, "step0", res)
        else:
            print(f"1. step-0 sanity check: step0 run {s0['status']}")
        trained = load_run(root, model, "step143000")
        res["step143000_status"] = trained["status"]
        meets[model] = None
        if trained["status"] != "complete":
            print(f"2. H5 at step143000: run {trained['status']}")
            continue
        if not sanity and not override:
            res["step143000"] = "withheld: step-0 sanity check not passed"
            print("2. H5 at step143000: WITHHELD (step-0 sanity check not passed or not complete)")
            continue
        stats, n_sig, n = units_with_bh(trained)
        ok = meets_criterion(n_sig, n)
        meets[model] = ok
        if model == "410m" and s0["status"] == "complete":
            done_410m = max(d for d in (s0["done"], trained["done"]) if d is not None)
        flag = "  [INVALID: sanity override]" if override and not sanity else ""
        res["step143000"] = dict(n_significant=n_sig, n_units=n, meets=ok, invalid=bool(flag),
                                 units=jsonable_units(stats))
        print(f"2. H5 at step143000: D > 0 significant (BH q = {Q}) in {n_sig} of {n} units; needs "
              f"{(n + 1) // 2} -> {'MEETS' if ok else 'DOES NOT MEET'} the criterion{flag}")
        effect_table(stats, "step143000")
        report_secondary(root, model, "step143000", res)

    verdict, why = cross_size_verdict(meets, done_410m, today)
    invalid = bool(override)
    report["verdict_a4_5"] = dict(verdict=verdict, explanation=why, meets=meets, invalid=invalid,
                                  done_410m=str(done_410m) if done_410m else None, today=str(today))
    report["verdict"] = amendment5_verdict(report["models"], invalid=invalid)
    tag = "  [INVALID: printed under a sanity override]" if invalid else ""
    print(f"\nH5 across sizes, A4.5 rule: {verdict.upper()} ({why}){tag}")
    print(f"H5 across sizes, A5 rule (operative): {report['verdict']['verdict'].upper()} "
          f"({report['verdict']['explanation']}){tag}")
    return report


def per_model_reports(report):
    """{model: JSON-able record}: the model's results plus the shared settings and verdicts."""
    shared = {k: v for k, v in report.items() if k != "models"}
    return {m: dict(shared, model=m, results=res) for m, res in report["models"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=H5_ROOT)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--override-sanity", metavar="REASON",
                    help="debugging only: show step143000 results despite a failed step-0 check (logged)")
    args = ap.parse_args()
    models = [m for m in MODELS if m in args.models or m in A5_MODELS]
    report = analyze(args.root, models, args.override_sanity)
    args.root.mkdir(parents=True, exist_ok=True)
    for m, rec in per_model_reports(report).items():
        path = args.root / f"analysis_{m}.json"
        path.write_text(json.dumps(rec, indent=1))
        print(f"written {path}")


if __name__ == "__main__":
    main()

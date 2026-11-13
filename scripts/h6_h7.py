"""H6 and H7 (A9.5, A9.6): the pre-registered counts, consequences and kill criteria, from committed records.

Inputs, all committed in results/extension/:
  step0_check_<model>.json          A9.3 verdict, all five models
  ext_<model>_<rev>.json            extension_run.py records at step1000, step72000, step143000,
                                    and at step512 and step36000 (the A9.11.2 reference medians)
  lfs_hash_audit.json, provenance_*.json, hf_meta.json   checkpoint validity (A9.10.2)
and the thresholds in results/synthetic/ (A9.2), including any 500-simulation fallback.

H6, per model (A9.5). A matrix fails if its best-case KS exceeds its shape's (a)
threshold at both step72000 and step143000. It is undecided, and so not failing,
if at either checkpoint (1) its best-case optimum lies on the boundary of the
sigma / sigma_hat search range (robustness_best_mp_fit.GRID: 0.25 or 2.0), or
(2) its shape used the A9.2 fallback and the statistic lies inside that shape's
order-statistic 95% CI. The criterion holds if at least 92 of 96 (1B), 137 of 144
(1.4B), 183 of 192 (2.8B, 6.9B) or 206 of 216 (12B) matrices fail.

H7, per model (A9.6). A matrix fails if its bulk KS exceeds the (a) threshold at
step1000; undecided as (2) above. The criterion holds if at least 49 of 96, 73 of
144, 97 of 192 or 109 of 216 matrices fail.

A model counts as not meeting a hypothesis, whatever its count, if
  - it failed its A9.3 step-0 check (A9.3, A9.5, A9.6);
  - a restart is detected at a checkpoint the hypothesis uses (step72000 or
    step143000 for H6, step1000 for H7). A9.11.2: the median sketch cosine with own
    step0 over Q, K, V and mlp.dense_h_to_4h (A9.9) exceeds 0.9, and exceeds the
    median of the previous analysed checkpoint (step512 for step1000, step36000 for
    step72000, step72000 for step143000) by more than 0.05 (restart_rule.is_restart);
  - a checkpoint the hypothesis uses is invalid under A9.10.2;
  - it is Pythia-2.8B (A9.10.3: its analyses are an exploratory replication only).
Counts are still reported for such models, descriptively.

Kill criteria: H6 fails if its criterion holds in fewer than 4 of the 5 models;
likewise H7.

Every record must be present for the counted models (1B, 1.4B, 6.9B, 12B),
except a checkpoint that A9.10.2 makes invalid; otherwise the script refuses.
Each record is checked against the file selection A9.10.2 makes now, the pinned
commit, and the current thresholds.

Output: h6_h7.json in --out-dir (default results/extension/ on the Mac), and the
verdicts printed.
"""
import argparse
import json
from pathlib import Path

import outputs
from derive_regime_thresholds import OUT_DIR as THRESHOLD_DIR, load_thresholds
from extension_run import AUDIT, COUNTED, EXPLORATORY, HF_META, InvalidCheckpoint, choose_files
from restart_rule import PREVIOUS, is_restart
from step0_extension import N_MATRICES

MODELS = ["1b", "1.4b", "2.8b", "6.9b", "12b"]
H6_REVS, H7_REVS = ["step72000", "step143000"], ["step1000"]
H6_REQUIRED = {"1b": 92, "1.4b": 137, "2.8b": 183, "6.9b": 183, "12b": 206}  # A9.5 table
H7_REQUIRED = {"1b": 49, "1.4b": 73, "2.8b": 97, "6.9b": 97, "12b": 109}     # A9.6 table
KILL_MIN_MODELS = 4


def fallback_cis(threshold_dir=None):
    """{shape: (lo, hi)} of the (a) threshold's 95% CI, for shapes that used the A9.2 500-simulation fallback."""
    out = {}
    for path in sorted(Path(threshold_dir or THRESHOLD_DIR).glob("regime_thresholds*.json")):
        d = json.loads(path.read_text())
        listed = set(d.get("settings", {}).get("fallback_shapes") or [])
        for shape, th in d["thresholds"].items():
            if shape in listed or th.get("reps") == 500:
                out[shape] = tuple(th["ks_q99_ci95"])
    return out


def undecided_reasons(cell, stat, cis, boundary):
    reasons = []
    if boundary and cell["sigma_ratio_at_grid_edge"]:
        reasons.append("best-case optimum on the sigma/sigma_hat search boundary")
    ci = cis.get(cell["shape"])
    if ci is not None and ci[0] <= cell[stat] <= ci[1]:
        reasons.append("fallback shape, statistic inside the threshold CI")
    return reasons


def count_h6(rec72, rec143, cis):
    """Per-matrix H6 outcome and the number failing."""
    per, n_fail = {}, 0
    for key, c72 in rec72["matrices"].items():
        c143 = rec143["matrices"][key]
        und = [f"{r} at {rev}" for rev, c in (("step72000", c72), ("step143000", c143))
               for r in undecided_reasons(c, "best_ks", cis, boundary=True)]
        exceeds = all(c["best_ks"] > c["ks_threshold"] for c in (c72, c143))
        fails = exceeds and not und
        n_fail += fails
        per[key] = dict(fails=fails, exceeds_both=exceeds, undecided=und,
                        best_ks_over_threshold=[c72["best_ks"] / c72["ks_threshold"],
                                                c143["best_ks"] / c143["ks_threshold"]])
    return per, n_fail


def count_h7(rec1000, cis):
    per, n_fail = {}, 0
    for key, c in rec1000["matrices"].items():
        und = undecided_reasons(c, "bulk_ks", cis, boundary=False)
        exceeds = c["bulk_ks"] > c["ks_threshold"]
        fails = exceeds and not und
        n_fail += fails
        per[key] = dict(fails=fails, exceeds=exceeds, undecided=und, bulk_ks_over_threshold=c["bulk_ks"] / c["ks_threshold"])
    return per, n_fail


def load_record(model, rev, committed, audit, meta, thresholds):
    """(record or None, invalid reason or None) for one checkpoint, checked against A9.10.2 and the pins."""
    try:
        sel = choose_files(model, rev, audit, committed)
    except InvalidCheckpoint as e:
        return None, str(e)
    except SystemExit:
        if model in EXPLORATORY:  # e.g. its format check is not committed yet: no record to read
            return None, None
        raise
    path = Path(committed) / f"ext_{model}_{rev}.json"
    if not path.exists():
        return None, None
    rec = json.loads(path.read_text())
    pinned = meta["pythia"][f"EleutherAI/pythia-{model}"]["branches"][rev]["commit"]
    if rec["commit"] != pinned or rec["commit"] != sel["commit"]:
        raise SystemExit(f"{path.name}: commit {rec['commit']} is not the pinned {pinned}")
    if rec["files"] != sel["sha256"] or rec["format"] != sel["format"]:
        raise SystemExit(f"{path.name}: files {rec['files']} are not the A9.10.2 selection {sel['sha256']}")
    for s, th in rec["thresholds"].items():
        if thresholds[s] != th:
            raise SystemExit(f"{path.name}: thresholds for {s} differ from the committed thresholds")
    if rec["n_matrices"] != N_MATRICES[model] or len(rec["matrices"]) != N_MATRICES[model]:
        raise SystemExit(f"{path.name}: {len(rec['matrices'])} matrices, expected {N_MATRICES[model]}")
    return rec, None


def analyse(committed=None, threshold_dir=None):
    committed = Path(committed or outputs.COMMITTED_DIR)
    audit = json.loads(Path(AUDIT).read_text())
    meta = json.loads(Path(HF_META).read_text())
    fc = json.loads((committed / "format_check.json").read_text())
    if fc["verdict"] != "PASS":
        raise SystemExit("the A9.4 format check did not pass: the extension stopped (A9.4)")
    thresholds = load_thresholds()
    cis = fallback_cis(threshold_dir)
    out = dict(models={}, fallback_shapes=sorted(cis))
    for model in MODELS:
        a93_path = committed / f"step0_check_{model}.json"
        if not a93_path.exists():
            raise SystemExit(f"no committed {a93_path.name}: every A9.3 step-0 result is needed (A9.8 step 4)")
        a93 = json.loads(a93_path.read_text())["verdict"]
        recs, invalid, missing = {}, {}, []
        for rev in H7_REVS + H6_REVS + sorted({PREVIOUS[r] for r in H7_REVS + H6_REVS} - set(H6_REVS)):
            rec, why = load_record(model, rev, committed, audit, meta, thresholds)
            if rec is not None:
                recs[rev] = rec
            elif why is not None:
                invalid[rev] = why
            else:
                missing.append(rev)
        if missing and model in COUNTED:
            raise SystemExit(f"pythia-{model}: no committed record for {missing}; every counted checkpoint is needed")
        m = dict(role="counted" if model in COUNTED else "exploratory replication only (A9.10.3)",
                 a93_verdict=a93, invalid_checkpoints=invalid, missing_records=missing, n_matrices=N_MATRICES[model])
        for hyp, revs, required in (("H6", H6_REVS, H6_REQUIRED), ("H7", H7_REVS, H7_REQUIRED)):
            reasons = []
            if a93 != "PASS":
                reasons.append(f"A9.3 step-0 check {a93}")
            if model in EXPLORATORY:
                reasons.append("A9.10.3: Pythia-2.8B counts as not meeting H6 and H7")
            checks = {}
            for rev in revs:
                if rev in invalid:
                    reasons.append(f"{rev} invalid under A9.10.2")
                prev = PREVIOUS[rev]
                if rev in recs and prev in recs:
                    d = checks[rev] = is_restart(recs[rev]["step0_cosine"]["median"], recs[prev]["step0_cosine"]["median"])
                    if d["restart"]:
                        reasons.append(f"restart at {rev} (A9.11.2: median cosine with own step0 {d['median']:.4f} > "
                                       f"{d['threshold']}, and {d['rise']:+.4f} above {prev}'s {d['previous_median']:.4f})")
                elif rev in recs and model in COUNTED:
                    raise SystemExit(f"pythia-{model}: the A9.11.2 restart decision at {rev} needs {prev}, "
                                     f"which is {invalid.get(prev, 'missing')}")
            h = dict(required=required[model], restart_checks=checks)
            if all(rev in recs for rev in revs):
                per, n_fail = (count_h6(recs["step72000"], recs["step143000"], cis) if hyp == "H6"
                               else count_h7(recs["step1000"], cis))
                h.update(n_fail=n_fail, n_undecided=sum(bool(v["undecided"]) for v in per.values()),
                         criterion_holds=n_fail >= required[model], matrices=per)
            else:
                h.update(n_fail=None, criterion_holds=None)
            h["not_meeting_reasons"] = reasons
            h["meets"] = bool(not reasons and h["criterion_holds"])
            m[hyp] = h
        out["models"][model] = m
    for hyp in ("H6", "H7"):
        meeting = [mm for mm in MODELS if out["models"][mm][hyp]["meets"]]
        out[hyp] = dict(models_meeting=meeting, n_meeting=len(meeting), needed=KILL_MIN_MODELS,
                        verdict="SUPPORTED (criterion holds in at least 4 of 5 models)" if len(meeting) >= KILL_MIN_MODELS
                        else "FAILS (criterion holds in fewer than 4 of 5 models)")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    outputs.add_out_dir(p)
    args = p.parse_args()
    out = outputs.out_dir(args.out_dir)
    outputs.refuse_existing(out, ["h6_h7.json"])
    res = analyse()
    (out / "h6_h7.json").write_text(json.dumps(res, indent=1))
    print(f"fallback shapes (A9.2): {res['fallback_shapes'] or 'none'}")
    for hyp, what in (("H6", "fail best-case (a) at step72000 and step143000"), ("H7", "fail (a) at step1000")):
        print(f"\n{hyp}: matrices that {what}")
        for model in MODELS:
            h, m = res["models"][model][hyp], res["models"][model]
            count = "-" if h["n_fail"] is None else f"{h['n_fail']}/{m['n_matrices']}"
            und = f", {h['n_undecided']} undecided" if h.get("n_undecided") else ""
            status = "MEETS" if h["meets"] else "does not meet"
            why = f" ({'; '.join(h['not_meeting_reasons'])})" if h["not_meeting_reasons"] else ""
            rs = ", ".join(f"{r} {d['median']:.3f} ({d['rise']:+.3f} vs {d['previous_median']:.3f})"
                           for r, d in h["restart_checks"].items())
            print(f"  pythia-{model:<5} {count:>8} (needs {h['required']}){und}; cosine with step0: {rs or '-'}"
                  f" -> {status}{why}")
        r = res[hyp]
        print(f"VERDICT {hyp}: {r['verdict']}; models meeting it: {r['n_meeting']} {r['models_meeting']}")
    print(f"\nwrote {out / 'h6_h7.json'}")


if __name__ == "__main__":
    main()

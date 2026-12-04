"""Reproduce the paper's figures and tables from tracked results, and check its headline numbers.

    python scripts/reproduce_paper.py              # regenerate every figure and table, then check numbers
    python scripts/reproduce_paper.py --check-only # check numbers only (no figure is rewritten)

1. Runs every figure and table script in scripts/figures/ (FIGURE_SCRIPTS), each of which reads only
   committed files under results/ and writes into paper/figures/ or paper/tables/.
2. Checks each headline number quoted in the paper (CHECKS) against the results file it comes from:
   the value is recomputed from the file and rounded as the paper prints it.
3. Exits non-zero if any script fails, any figure included by the paper has no script here, or any
   number does not match.

No weights are read and nothing under results/ is written.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "scripts" / "figures"
PAPER = ROOT / "paper"

# script -> the files it writes (paper/figures/*.pdf, or paper/tables/*.tex)
FIGURE_SCRIPTS = {
    "ecdf.py": ["ecdf_trained_vs_control.pdf", "ecdf_trained_vs_control_best.pdf", "ecdf_trained_onset.pdf"],
    "trap.py": ["trap.pdf", "trap_by_type.pdf"],
    "gate_stats.py": ["gate_stats.pdf"],
    "regime_trajectory.py": ["regime_trajectory.pdf", "regime_trajectory_by_type.pdf"],
    "replication.py": ["replication.pdf"],
    "onset.py": ["onset.pdf"],
    "h6_h7_outcome.py": ["h6_h7_outcome.pdf"],
    "scaling.py": ["scaling.pdf"],
    "coverage.py": ["coverage.pdf"],
    "h5_effects.py": ["h5_effects.pdf"],
    "aa_rates.py": ["aa_rates.pdf"],
    "olmo_early_by_type.py": ["olmo_early_by_type.pdf"],
    "restart_cosine.py": ["restart_cosine.pdf"],
    "a11_control.py": ["a11_control.pdf"],
    "gate_vs_controls.py": ["gate_vs_controls.pdf"],
    "aa_families_table.py": ["aa_families.tex"],
    "ff_thresholds_table.py": ["ff_thresholds.tex"],
    "ecdf_peaks_table.py": ["ecdf_peaks.tex"],
    "a17_bands_table.py": ["a17_bands.tex"],
    "ff_bands_table.py": ["ff_bands.tex"],
    "h5_draws_table.py": ["h5_draws.tex"],
}


def load(rel):
    return json.loads((RES / rel).read_text())


# ---------------------------------------------------------------- computations from the records

def _stage1_trained_best():
    b = load("stage1/summary_best_mp_fit.json")["models"]
    return {m: [x for k, x in v["matrices"].items() if k.split("/")[0] in ("step72000", "step143000")]
            for m, v in b.items()}


def _ext_trained(models=("1b", "1.4b", "6.9b", "12b")):
    out = []
    for m in models:
        for st in ("72000", "143000"):
            out += list(load(f"extension/ext_{m}_step{st}.json")["matrices"].values())
    return out


def _m(x):
    return int(x["shape"].split("x")[0])


def retained(which, stat):
    rows = sum(_stage1_trained_best().values(), []) if which == "stage1" else _ext_trained()
    f = [x["n_bulk"] / _m(x) for x in rows]
    return float(np.median(f) if stat == "median" else np.min(f))


def best_ratio_median(model):
    rows = _stage1_trained_best()[model]
    return float(np.median([x["best_ks"] / x["ks_threshold"] for x in rows]))


def stage1_best_passes():
    return sum(x["pass_a_best"] for x in sum(_stage1_trained_best().values(), []))


def stage1_trained_count():
    return len(sum(_stage1_trained_best().values(), []))


def step0_counts():
    """(no value above tau99, passing (a) and (b)) over the 252 main-run step-0 matrices."""
    r0 = ab = 0
    for m in ("70m", "160m", "410m"):
        for v in load(f"stage1/summary_trajectory_{m}.json")["summary"].values():
            r0 += sum(x == 0 for x in v["step0"]["r_tw99"]["per_layer"])
            ab += v["step0"]["pass_ab"]
    return r0, ab


def binom_tail(n, k, p=0.01):
    return 1 - sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k))


def h67(h, model, key):
    return load("extension/h6_h7.json")["models"][model][h][key]


def h5(model, field):
    return load(f"h5/analysis_{model}.json")["verdict"]["inputs"][model][field]


def aa_range(field):
    v = [r["pooled"][field] for r in load("h5/aa_diagnostic.json")["results"].values()]
    return min(v), max(v)


def control_pass_a():
    c = load("extension/a11_control_summary.json")["cells"].values()
    return sum(x["pass_a"]["k"] for x in c), sum(x["pass_a"]["n"] for x in c)


def _desc_cells():
    return [load(f"extension/a11_control_desc_cell{i:02d}.json") for i in range(36)]


def control_ff_passes(f):
    return sum(c["ff_pass_counts"][f] for c in _desc_cells())


def control_cells_no_ff():
    return sum(all(v == 0 for v in c["ff_pass_counts"].values()) for c in _desc_cells())


def control_identity_ok():
    return sum(c["n_identity_ok"] for c in _desc_cells())


def _trained_curve_summaries(scale):
    sys.path.insert(0, str(ROOT / "scripts"))
    import a11  # noqa: E402
    out = []
    for m in ("160m", "1b", "12b"):
        for v in load(f"extension/a11_ecdf_{m}.json")["matrices"].values():
            out.append(a11.curve_summary(v["curves"]["step143000"][scale]))
    return out


def trained_curve(scale, key, stat):
    v = [s[key] for s in _trained_curve_summaries(scale)]
    return float(min(v) if stat == "min" else max(v))


def trap_real(stat):
    d = load("exploratory/trap_exact_floor.json")["real"]
    return d[stat]


def trap_synth(rho, key):
    runs = load("synthetic/synthetic_validation_rho_w2.json")["runs"]
    return float(np.mean([runs[s][rho][key] for s in runs]))


def rho_hat(stat):
    t = load("exploratory/trap_real_data.json")["models"]
    v = [x["rho_hat"] for m in t for x in t[m]["matrices"].values()]
    return min(v) if stat == "min" else max(v)


def coverage(family, cond, field):
    return load("synthetic/coverage_tails.json")["coverage"][family][cond][field]


def olmo_pass_from(step_prefix):
    d = load("extension/summary_olmo_early.json")
    revs = d["checkpoints"][[c.split("-")[0] for c in d["checkpoints"]].index(step_prefix):]
    return sum(d["pass_counts"][r]["all"]["pass_a"] for r in revs)


def thresholds(key, stat):
    vals = []
    for f in ("regime_thresholds.json", "regime_thresholds_70m_410m.json", "regime_thresholds_olmo_1b.json",
              "regime_thresholds_pythia_large.json"):
        d = load(f"synthetic/{f}")
        for k, v in _iter_threshold_entries(d):
            if k == key:
                vals.append(v)
    return min(vals) if stat == "min" else max(vals)


def _iter_threshold_entries(d):
    """(stat name, value) for every per-shape threshold in a regime_thresholds file."""
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("ks_q99", "ipr_q99") and isinstance(v, (int, float)):
                yield k, float(v)
            else:
                yield from _iter_threshold_entries(v)
    elif isinstance(d, list):
        for v in d:
            yield from _iter_threshold_entries(v)


def step0_cosine(model, rev="step1000"):
    return load(f"extension/ext_{model}_{rev}.json")["step0_cosine"]["median"]


# ---------------------------------------------------------------- the manifest
# (paper text, value as printed, function, rounding: number of decimals or None for exact integers)

def control_cell_median_ratio(agg):
    """min or max over the 36 cells of the per-cell median bulk KS over threshold at sigma_hat."""
    meds = []
    for i in range(36):
        d = load(f"extension/a11_control_cell{i:02d}.json")
        t = d["thresholds"]["ks_q99"]
        v = sorted(x["bulk_ks"] / t for x in d["matrices"])
        meds.append((v[49] + v[50]) / 2)
    return agg(meds)


def h6_12b_a11_boundary():
    """12B matrices failing at both H6 checkpoints, counting A11.0 boundary optima (sigma/sigma_hat <= 0.251303) as undecided."""
    r = {st: load(f"extension/ext_12b_step{st}.json")["matrices"] for st in (72000, 143000)}
    return sum(1 for k in r[72000] if not r[72000][k]["pass_a_best"] and not r[143000][k]["pass_a_best"]
               and all(r[st][k]["sigma_ratio"] > 0.251303 for st in r))


def _a15_panel_stats():
    """A15 controls of the cells of the fig:ecdf panels (both families of each representative's r/m band):
    per-cell medians of the largest positive ECDF - MP difference at sigma_hat, and that difference over
    the excluded fraction r/m for every replicate. Same band assignment as scripts/figures/ecdf_peaks_table.py."""
    sys.path.insert(0, str(FIG_DIR))
    sys.path.insert(0, str(ROOT / "scripts"))
    import a11
    from ecdf import FAMILIES, MODELS, band_for, cell_index
    bands = json.loads((RES / "extension" / "a11_control_summary.json").read_text())["trained"]
    cells = set()
    for m in MODELS:
        for v in json.loads((RES / "extension" / f"a11_ecdf_{m}.json").read_text())["matrices"].values():
            c = a11.curve_summary(v["curves"]["step143000"]["sigma_hat"])
            cells |= {cell_index(v["shape"], band_for(c["excluded_fraction"], bands[v["shape"]]), f) for f in FAMILIES}
    med, amp = [], []
    for i in sorted(cells):
        reps = json.loads((RES / "extension" / f"a11_control_desc_cell{i:02d}.json").read_text())["replicates"]
        med.append(float(np.median([r["sigma_hat"]["max_pos"] for r in reps])))
        amp += [r["sigma_hat"]["max_pos"] / r["sigma_hat"]["excluded_fraction"] for r in reps]
    return dict(cells=sorted(cells), max_pos_medians=med, amplitude=amp)


def _ecdf_peak_rows():
    """Per shape (tab:ecdf-peaks): control peak locations over the replicates of the cells of its panels."""
    sys.path.insert(0, str(FIG_DIR))
    from ecdf_peaks_table import rows
    return rows()


def _a11_band_ranges():
    """Per A11 band: (shape, smallest trained best-case KS / threshold, largest control value over both families)."""
    sys.path.insert(0, str(FIG_DIR))
    from a11_control import FAMILIES, LEVELS, SHAPES, control, trained_bands
    out = []
    for sh in SHAPES:
        tb = trained_bands(sh)
        for lv in LEVELS:
            out.append((sh, min(r[3] for r in tb[lv]), max(max(control(sh, lv, f)[1]) for f in FAMILIES)))
    return out


def a11_best_separated(square):
    sq = ("768x768", "2048x2048", "5120x5120")
    return sum(1 for sh, t, c in _a11_band_ranges() if (sh in sq) == square and t > c)


def fig1_trained_failing():
    sys.path.insert(0, str(FIG_DIR))
    from a11_control import SHAPES, trained
    return sum(1 for sh in SHAPES for r in trained(sh) if r[2] > 1)


A17_SQUARE = ("768x768", "2048x2048", "5120x5120")


def a17_bands(scale, shapes=None, only=None):
    """Counted A17 band results at one scale (a17_summary.json), optionally for some shapes and only
    separated (only=True) or not separated (only=False) bands."""
    d = load("extension/a17_summary.json")["scales"][scale]["shapes"]
    return [b for s, v in d.items() if shapes is None or s in shapes for b in v["bands"].values()
            if b is not None and (only is None or b["separated"] == only)]


def a17_detected_deviation(agg):
    """min or max over the matched A17 cells of (confirmation median detected fraction - target) / target."""
    c = load("extension/a17_summary.json")["cells"].values()
    return agg((x["median_detected"] - x["target"]) / x["target"] for x in c if x["status"] == "matched")


def a17_shapes_separated(scale):
    return sum(v["separated"] for v in load("extension/a17_summary.json")["scales"][scale]["shapes"].values())


def a20_bands():
    return [b for b in load("extension/a20_descriptive.json")["bands"].values() if b is not None]


def a20_family_counts(scale, field, shapes=None, family=None):
    return sum(f["counts"][field] for k, b in load("extension/a20_descriptive.json")["bands"].items() if b is not None
               and (shapes is None or k.split("/")[0] in shapes)
               for name, f in b["i"][scale]["families"].items() if family is None or name == family)


def a20_rel(scale, agg):
    return agg(f["vs_trained"]["relative"] for b in a20_bands() for f in b["ii"][scale]["families"].values())


def from_step8000(field):
    """Matrix-checkpoint observations of the 30 Pythia runs (seed 0 from Stage 1, PolyPythia seeds 1-9) at
    step >= 8000, without the two restarted final checkpoints (A6.2): their number (field="n") or the
    number passing gate (a) (field="pass_a"). Read from the tracked summaries: seed 0 from
    stage1/summary_trajectory_<size>.json, seeds 1-9 from exploratory/summary_polypythia_excl_restarts.json,
    whose exclusions must be those of exploratory/gate_a_passes.json."""
    poly = load("exploratory/summary_polypythia_excl_restarts.json")
    assert sorted(poly["excluded"]) == sorted(load("exploratory/gate_a_passes.json")["excluded"])
    total = 0
    for s in ("70m", "160m", "410m"):
        for steps in load(f"stage1/summary_trajectory_{s}.json")["summary"].values():
            for st, v in steps.items():
                if int(st[4:]) >= 8000:
                    total += len(v["bulk_ks"]["per_layer"]) if field == "n" else v["pass_a"]
    for types in poly["summary"].values():
        for steps in types.values():
            for st, v in steps.items():
                if int(st[4:]) >= 8000:
                    total += sum(c["n_layers"] if field == "n" else c["pass_a"] for c in v["per_seed"].values())
    return total


def olmo_trained(field):
    """OLMo-1B matrices at the two trained checkpoints (steps 727000 and 1454000), from the tracked
    exploratory/summary_olmo.json: the number at each (field="n", the same at both) or the total passing
    gate (a) (field="pass_a")."""
    d = load("exploratory/summary_olmo.json")["summary"]
    revs = [r for r in next(iter(d.values())) if r.startswith(("step727000", "step1454000"))]
    assert len(revs) == 2
    if field == "n":
        ns = {sum(len(v[r]["bulk_ks"]["per_layer"]) for v in d.values()) for r in revs}
        assert len(ns) == 1
        return ns.pop()
    return sum(v[r]["pass_a"] for v in d.values() for r in revs)


def trap_over_floor(rho):
    """Synthetic bottom overlap over the exact independent-noise floor, mean over the three seeds."""
    return load("exploratory/trap_exact_floor.json")["synthetic"]["by_rho"][rho]["mean_obs"]


def _ff_bands():
    sys.path.insert(0, str(FIG_DIR))
    from ff_bands_table import rows
    return rows()


def ff_band(stat):
    """Fixed-fraction comparison per band (tab:ff-bands): 'n' bands; 'ratio' smallest trained value over the
    larger control maximum; 'tmin' smallest trained value; 'cmax' larger control maximum; 'fam_max' each
    family's control maximum (two per band); and 'separated' the bands whose smallest trained value exceeds
    the larger control maximum."""
    r = _ff_bands()
    cmax = [max(b["S1"][2], b["S2"][2]) for b in r]
    if stat == "n":
        return len(r)
    if stat == "separated":
        return sum(b["tmin"] > c for b, c in zip(r, cmax))
    return {"ratio": [b["tmin"] / c for b, c in zip(r, cmax)], "tmin": [b["tmin"] for b in r], "cmax": cmax,
            "fam_max": [b[f][2] for b in r for f in ("S1", "S2")]}[stat]


def stage1_grid_edge(stat):
    """Stage 1 trained best-case optima within the first grid step of the lower search edge
    (sigma/sigma_hat <= 0.251303, A11.0): their number, or the min/max of their best KS over threshold."""
    v = [x["best_ks"] / x["ks_threshold"] for xs in _stage1_trained_best().values() for x in xs
         if round(x["sigma_ratio"], 6) <= 0.251303]  # the first grid point is stored as 0.2513034...
    return len(v) if stat == "n" else (min(v) if stat == "min" else max(v))


INIT_MODELS = ("70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b")


def init_ratio(model):
    return load("extension/init_scales.json")["models"][model]["output_to_other_ratio"]


CHECKS = [
    ("Stage 1 trained matrix-checkpoints (best case)", 504, stage1_trained_count, None),
    ("Stage 1 best-case passes", 0, stage1_best_passes, None),
    ("Stage 1 bulk-vector test passes at steps 72000 and 143000 (189 of 504)", 189,
     lambda: sum(v[s]["pass_b"] for m in ("70m", "160m", "410m")
                 for v in json.loads((RES / "stage1" / f"summary_{m}.json").read_text())["matrices"].values()
                 for s in ("step72000", "step143000")), None),
    ("best-case KS / threshold median, 70M", 3.4, lambda: best_ratio_median("70m"), 1),
    ("best-case KS / threshold median, 160M", 4.3, lambda: best_ratio_median("160m"), 1),
    ("best-case KS / threshold median, 410M", 4.5, lambda: best_ratio_median("410m"), 1),
    ("retained bulk at optimum, median, 70M-410M (77%)", 0.77, lambda: retained("stage1", "median"), 2),
    ("retained bulk at optimum, median, 1B-12B (83%)", 0.83, lambda: retained("ext", "median"), 2),
    ("retained bulk at optimum, minimum, 70M-410M (37%)", 0.37, lambda: retained("stage1", "min"), 2),
    ("retained bulk at optimum, minimum, 1B-12B (38%)", 0.38, lambda: retained("ext", "min"), 2),
    ("step-0 matrices with no value above tau99", 247, lambda: step0_counts()[0], None),
    ("step-0 matrices passing (a) and (b)", 251, lambda: step0_counts()[1], None),
    ("step-0 binomial p, 5 of 252", 0.11, lambda: binom_tail(252, 5), 2),
    ("step-0 binomial p, 2 of 36 (70M)", 0.050, lambda: binom_tail(36, 2), 3),
    ("step-0 binomial p, 5 of 252, exact", 0.1105, lambda: binom_tail(252, 5), 4),
    ("step-0 binomial p, 2 of 36 (70M), exact", 0.0503, lambda: binom_tail(36, 2), 4),
    ("H6 1B failing", 95, lambda: h67("H6", "1b", "n_fail"), None),
    ("H6 1.4B failing", 144, lambda: h67("H6", "1.4b", "n_fail"), None),
    ("H6 6.9B failing", 192, lambda: h67("H6", "6.9b", "n_fail"), None),
    ("H6 12B failing", 216, lambda: h67("H6", "12b", "n_fail"), None),
    ("H6 12B required", 206, lambda: h67("H6", "12b", "required"), None),
    ("H7 1B failing", 72, lambda: h67("H7", "1b", "n_fail"), None),
    ("H7 1.4B failing", 104, lambda: h67("H7", "1.4b", "n_fail"), None),
    ("H7 6.9B failing", 65, lambda: h67("H7", "6.9b", "n_fail"), None),
    ("H7 6.9B required", 97, lambda: h67("H7", "6.9b", "required"), None),
    ("H7 12B failing", 72, lambda: h67("H7", "12b", "n_fail"), None),
    ("H7 12B required", 109, lambda: h67("H7", "12b", "required"), None),
    ("H6 models meeting", 4, lambda: load("extension/h6_h7.json")["H6"]["n_meeting"], None),
    ("H7 models meeting", 2, lambda: load("extension/h6_h7.json")["H7"]["n_meeting"], None),
    ("H5 160M significant units at step 143000", 24, lambda: h5("160m", "step143000_n_significant"), None),
    ("H5 160M step-0 significant units", 30, lambda: h5("160m", "step0_n_significant"), None),
    ("H5 70M step-0 significant units", 20,
     lambda: load("h5/analysis_160m.json")["verdict"]["inputs"]["70m"]["step0_n_significant"], None),
    ("H5 draw-level median t, 160M", -1.21,
     lambda: load("h5/draw_level.json")["results"]["160m/step143000"]["D"]["t_median"], 2),
    ("A/A unadjusted rate, lowest (35%)", 0.35, lambda: aa_range("frac_p01")[0], 2),
    ("A/A unadjusted rate, highest (41%)", 0.41, lambda: aa_range("frac_p01")[1], 2),
    ("A11.1 controls passing gate (a)", 0, lambda: control_pass_a()[0], None),
    ("A11.1 control matrices", 3600, lambda: control_pass_a()[1], None),
    ("A15 replicates passing the identity check", 360, control_identity_ok, None),
    ("A15 control passes at f = 0.5", 115, lambda: control_ff_passes("0.5"), None),
    ("A15 control passes at f = 0.6", 57, lambda: control_ff_passes("0.6"), None),
    ("A15 control passes at f = 0.7", 10, lambda: control_ff_passes("0.7"), None),
    ("A15 control cells passing at no f", 17, control_cells_no_ff, None),
    ("trained ECDF excess at sigma_hat, smallest", 0.046, lambda: trained_curve("sigma_hat", "max_pos", "min"), 3),
    ("trained ECDF excess at sigma_hat, largest", 0.124, lambda: trained_curve("sigma_hat", "max_pos", "max"), 3),
    ("trained ECDF excess location, lowest (x lambda+)", 0.05,
     lambda: trained_curve("sigma_hat", "max_pos_at", "min"), 2),
    ("trained ECDF excess location, highest (x lambda+)", 0.32,
     lambda: trained_curve("sigma_hat", "max_pos_at", "max"), 2),
    ("trained excluded fraction, smallest", 0.084, lambda: trained_curve("sigma_hat", "excluded_fraction", "min"), 3),
    ("trained excluded fraction, largest", 0.188, lambda: trained_curve("sigma_hat", "excluded_fraction", "max"), 3),
    ("trained best-case largest |difference|, smallest", 0.017, lambda: trained_curve("best_case", "sup", "min"), 3),
    ("trained best-case largest |difference|, largest", 0.047, lambda: trained_curve("best_case", "sup", "max"), 3),
    ("real trap ratio, smallest", 1.97, lambda: trap_real("min"), 2),
    ("real trap ratio, largest (about 119)", 119, lambda: trap_real("max"), 0),
    ("rho_hat, smallest", 0.64, lambda: rho_hat("min"), 2),
    ("rho_hat, largest", 0.98, lambda: rho_hat("max"), 2),
    ("synthetic bottom overlap at rho = 0.8", 0.0332, lambda: trap_synth("0.8", "bottom_obs"), 4),
    ("synthetic bottom overlap at rho = 0.95", 0.1452, lambda: trap_synth("0.95", "bottom_obs"), 4),
    ("synthetic null mean at rho = 0.8", 0.0345, lambda: trap_synth("0.8", "bottom_null_mean"), 4),
    ("synthetic null mean at rho = 0.95", 0.1387, lambda: trap_synth("0.95", "bottom_null_mean"), 4),
    ("Gaussian null coverage, w = 0", 84, lambda: coverage("parametric", "gauss", "hits"), None),
    ("Gaussian null coverage, w = 2", 82,
     lambda: load("synthetic/coverage_tails.json")["coverage"]["gaussian_w2"]["hits"], None),
    ("t5 coverage", 80, lambda: coverage("parametric", "t5", "hits"), None),
    ("t5 misses below the band", 9, lambda: coverage("parametric", "t5", "below"), None),
    ("t3 coverage", 8, lambda: coverage("parametric", "t3", "hits"), None),
    ("power-law coverage", 2, lambda: coverage("parametric", "powerlaw", "hits"), None),
    ("criterion (c) MLP up", 80, lambda: coverage("criterion_c_160m", "mlp.dense_h_to_4h", "hits"), None),
    ("criterion (c) MLP down", 79, lambda: coverage("criterion_c_160m", "mlp.dense_4h_to_h", "hits"), None),
    ("OLMo matrices passing (a) from step 17000", 0, lambda: olmo_pass_from("step17000"), None),
    ("KS threshold, smallest", 0.00150, lambda: thresholds("ks_q99", "min"), 5),
    ("KS threshold, largest", 0.01412, lambda: thresholds("ks_q99", "max"), 5),
    ("IPR threshold, smallest", 3.149, lambda: thresholds("ipr_q99", "min"), 3),
    ("IPR threshold, largest", 3.697, lambda: thresholds("ipr_q99", "max"), 3),
    ("step-1000 cosine with step 0, 1B", 0.986, lambda: step0_cosine("1b"), 3),
    ("step-1000 cosine with step 0, 1.4B", 0.990, lambda: step0_cosine("1.4b"), 3),
    ("step-1000 cosine with step 0, 12B", 0.999, lambda: step0_cosine("12b"), 3),
    ("2.8B step-1000 matrices failing (a), verified files", 137,
     lambda: (lambda c: c["n"] - c["pass_a"])(load("extension/ext_2.8b_step1000.json")["pass_counts"]["all"]), None),
    ("H7 matrices needed, 2.8B", 97, lambda: load("extension/h6_h7.json")["models"]["2.8b"]["H7"]["required"], None),
    ("A11 control per-cell median KS / threshold, smallest", 2.1, lambda: control_cell_median_ratio(min), 1),
    ("A11 control per-cell median KS / threshold, largest", 42.5, lambda: control_cell_median_ratio(max), 1),
    ("best-case passing trained matrices, 768 and 2048 squares", 2,
     lambda: sum(load("extension/a11_control_secondary.json")["trained"][sh][lv]["pass_a_best"]
                 for sh in ("768x768", "2048x2048") for lv in ("p10", "p50", "p90")), None),
    ("trained matrices, 768 and 2048 squares", 416,
     lambda: sum(load("extension/a11_control_secondary.json")["trained"][sh][lv]["n"]
                 for sh in ("768x768", "2048x2048") for lv in ("p10", "p50", "p90")), None),
    ("threshold interval coverage, 1000 simulations (97.6%)", 0.976,
     lambda: load("synthetic/threshold_ci_coverage.json")["by_n"]["1000"]["coverage"], 3),
    ("threshold interval coverage, 200 simulations (85.0%)", 0.850,
     lambda: load("synthetic/threshold_ci_coverage.json")["by_n"]["200"]["coverage"], 3),
    ("probability all 200 simulations lie below the 99th percentile", 0.134,
     lambda: 1 - load("synthetic/threshold_ci_coverage.json")["by_n"]["200"]["max_possible_if_upper_is_max"], 3),
    ("threshold interval order statistics, 1000 simulations (983rd)", 983,
     lambda: load("synthetic/threshold_ci_coverage.json")["by_n"]["1000"]["order_statistics"][0], None),
    ("threshold interval order statistics, 1000 simulations (997th)", 997,
     lambda: load("synthetic/threshold_ci_coverage.json")["by_n"]["1000"]["order_statistics"][1], None),
    ("threshold interval order statistics, 200 simulations (195th)", 195,
     lambda: load("synthetic/threshold_ci_coverage.json")["by_n"]["200"]["order_statistics"][0], None),
    ("A17 matched cells", 35,
     lambda: sum(c["status"] == "matched" for c in load("extension/a17_summary.json")["cells"].values()), None),
    ("A17 detected fraction vs target, lowest (-7.9%)", -0.079, lambda: a17_detected_deviation(min), 3),
    ("A17 detected fraction vs target, highest (+5.7%)", 0.057, lambda: a17_detected_deviation(max), 3),
    ("A17 counted bands separated at sigma_hat", 17, lambda: len(a17_bands("sigma_hat", only=True)), None),
    ("A17 counted bands at sigma_hat", 17, lambda: len(a17_bands("sigma_hat")), None),
    ("A17 trained matrices compared in the 17 counted bands, sigma_hat (1024)", 1024,
     lambda: sum(b["n_trained"] for b in a17_bands("sigma_hat")), None),
    ("A17 trained matrices compared in the 17 counted bands, best case (1024)", 1024,
     lambda: sum(b["n_trained"] for b in a17_bands("best_case")), None),
    ("A17 sigma_hat, lowest fraction of trained below the control minimum (75%)", 0.75,
     lambda: min(b["frac_below_control_min"] for b in a17_bands("sigma_hat")), 2),
    ("A17 best-case, lowest fraction below the control minimum, MLP shapes (81%)", 0.81,
     lambda: min(b["frac_below_control_min"] for b in a17_bands("best_case", ("768x3072", "2048x8192", "5120x20480")) ), 2),
    ("A17 best-case MLP bands, all separated", 9, lambda: len(a17_bands("best_case", ("768x3072", "2048x8192", "5120x20480"), True)), None),
    ("A17 best-case square counted bands", 8, lambda: len(a17_bands("best_case", A17_SQUARE)), None),
    ("A17 best-case square bands separated", 1, lambda: len(a17_bands("best_case", A17_SQUARE, True)), None),
    ("A17 best-case non-separated bands, largest control minimum (x lambda+)", 0.015,
     lambda: max(b["control_min"] for b in a17_bands("best_case", only=False)), 3),
    ("A17 best-case shapes separated", 3, lambda: a17_shapes_separated("best_case"), None),
    ("A17 sigma_hat shapes separated", 6, lambda: a17_shapes_separated("sigma_hat"), None),
    ("A17 trained matrices compared", 1056,
     lambda: sum(len(load(f"extension/a17_trained_{m}.json")["matrices"]) for m in ("160m", "1b", "1.4b", "12b")),
     None),
    ("A17 control replicates per band", 200, lambda: max(b["n_controls"] for b in a17_bands("sigma_hat")), None),
    ("A20 best-case control replicates with max_pos <= 0.001", 311, lambda: a20_family_counts("best_case", "amp_le_eps"), None),
    ("A20 of them in S2 square shapes (all)", 311,
     lambda: a20_family_counts("best_case", "amp_le_eps", A17_SQUARE, "S2"), None),
    ("A20 best-case control replicates of counted bands", 3400, lambda: a20_family_counts("best_case", "n"), None),
    ("A20 best-case control replicates with no positive excess", 156, lambda: a20_family_counts("best_case", "amp_zero"), None),
    ("A20 sigma_hat control replicates with max_pos <= 0.001", 0, lambda: a20_family_counts("sigma_hat", "amp_le_eps"), None),
    ("A20 trained matrices with max_pos <= 0.001, either scale", 0,
     lambda: sum(b["i"][sc]["trained"]["counts"]["amp_le_eps"] for b in a20_bands() for sc in ("sigma_hat", "best_case")), None),
    ("A20 sigma_hat family-bands within 10% of the trained median", 34,
     lambda: sum(f["vs_trained"]["within"] for b in a20_bands() for f in b["ii"]["sigma_hat"]["families"].values()), None),
    ("A20 best-case family-bands within 10% of the trained median", 4,
     lambda: sum(f["vs_trained"]["within"] for b in a20_bands() for f in b["ii"]["best_case"]["families"].values()), None),
    ("A20 best-case control excluded fraction below trained median, smallest gap (3%)", -0.03, lambda: a20_rel("best_case", max), 2),
    ("A20 best-case control excluded fraction below trained median, largest gap (54%)", -0.54, lambda: a20_rel("best_case", min), 2),
    ("A20 best-case shapes separated with max_pos <= 0.001 excluded", 4,
     lambda: load("extension/a20_descriptive.json")["shapes"]["best_case_excluding_le_eps"]["n_separated"], None),
    ("A20 bands separated, trained sigma_hat vs controls at true sigma", 17,
     lambda: sum(b["iii"]["trained_sigma_hat_vs_controls_true"]["separated"] for b in a20_bands()), None),
    ("A20 bands separated, trained best-case vs controls at true sigma", 17,
     lambda: sum(b["iii"]["trained_best_case_vs_controls_true"]["separated"] for b in a20_bands()), None),
    ("A20 5120x5120 best-case, excluding max_pos <= 0.001, fraction below control minimum p10", 0.94,
     lambda: load("extension/a20_descriptive.json")["bands"]["5120x5120/p10"]["i"]["best_case"]["comparison_excluding_le_eps"]["frac_below_control_min"], 2),
    ("A20 5120x5120 best-case, excluding max_pos <= 0.001, fraction below control minimum p50", 0.98,
     lambda: load("extension/a20_descriptive.json")["bands"]["5120x5120/p50"]["i"]["best_case"]["comparison_excluding_le_eps"]["frac_below_control_min"], 2),
    ("A20 5120x5120 best-case, excluding max_pos <= 0.001, fraction below control minimum p90", 0.99,
     lambda: load("extension/a20_descriptive.json")["bands"]["5120x5120/p90"]["i"]["best_case"]["comparison_excluding_le_eps"]["frac_below_control_min"], 2),
    ("A20 768/2048 square best-case control minimum excluding max_pos <= 0.001, smallest (x lambda+)", 0.005,
     lambda: min(load("extension/a20_descriptive.json")["bands"][f"{s}/{lv}"]["i"]["best_case"]["comparison_excluding_le_eps"]["control_min"]
                 for s in ("768x768", "2048x2048") for lv in ("p10", "p50") + (("p90",) if s == "2048x2048" else ())), 3),
    ("A20 768/2048 square best-case control minimum excluding max_pos <= 0.001, largest (x lambda+)", 0.051,
     lambda: max(load("extension/a20_descriptive.json")["bands"][f"{s}/{lv}"]["i"]["best_case"]["comparison_excluding_le_eps"]["control_min"]
                 for s in ("768x768", "2048x2048") for lv in ("p10", "p50") + (("p90",) if s == "2048x2048" else ())), 3),
    ("A20 768x768 p50 best-case trained median excluded fraction", 0.401,
     lambda: load("extension/a20_descriptive.json")["bands"]["768x768/p50"]["ii"]["best_case"]["trained"]["excluded"]["median"], 3),
    ("A20 768x768 p50 best-case S1 median excluded fraction", 0.201,
     lambda: load("extension/a20_descriptive.json")["bands"]["768x768/p50"]["ii"]["best_case"]["families"]["S1"]["excluded"]["median"], 3),
    ("A20 768x768 p50 best-case S2 median excluded fraction", 0.186,
     lambda: load("extension/a20_descriptive.json")["bands"]["768x768/p50"]["ii"]["best_case"]["families"]["S2"]["excluded"]["median"], 3),
    ("A20 trained sigma_hat vs controls at true sigma, smallest fraction below minimum", 0.75,
     lambda: min(b["iii"]["trained_sigma_hat_vs_controls_true"]["frac_below_control_min"] for b in a20_bands()), 2),
    ("A20 trained best-case vs controls at true sigma, smallest fraction below minimum", 0.81,
     lambda: min(b["iii"]["trained_best_case_vs_controls_true"]["frac_below_control_min"] for b in a20_bands()), 2),
    ("H6 12B failing, A11.0 boundary optima undecided", 214, h6_12b_a11_boundary, None),
    ("A17 best-case bands separated", 10, lambda: len(a17_bands("best_case", only=True)), None),
    ("A11 best-case gate, square bands with trained minimum above control maximum", 9, lambda: a11_best_separated(True), None),
    ("A11 best-case gate, rectangular bands overlapping", 4, lambda: 9 - a11_best_separated(False), None),
    ("Figure 1 trained observations failing gate (a) at sigma_hat", 1056, fig1_trained_failing, None),
    ("init std ratio, output to other, 1B", 0.198, lambda: init_ratio("1b"), 3),
    ("init std ratio, output to other, 1.4B", 0.132, lambda: init_ratio("1.4b"), 3),
    ("init std ratio, output to other, 6.9B", 0.125, lambda: init_ratio("6.9b"), 3),
    ("init std ratio, output to other, 12B", 0.118, lambda: init_ratio("12b"), 3),
    ("init std ratio, output to other, smallest of 8", 0.099, lambda: min(init_ratio(m) for m in INIT_MODELS), 3),
    ("init std ratio, output to other, largest of 8", 0.527, lambda: max(init_ratio(m) for m in INIT_MODELS), 3),
    # v1.1
    ("matrix-checkpoints from step 8000, 30 runs, restarts excluded", 9792, lambda: from_step8000("n"), None),
    ("of them passing gate (a)", 1, lambda: from_step8000("pass_a"), None),
    ("OLMo-1B matrices per trained checkpoint", 112, lambda: olmo_trained("n"), None),
    ("OLMo-1B matrices passing (a) at steps 727000 and 1454000", 0, lambda: olmo_trained("pass_a"), None),
    ("real-checkpoint overlap over the exact floor, attention-type medians, smallest (3.8)", 3.8,
     lambda: min(load("exploratory/trap_exact_floor.json")["real"]["attention_type_medians"]), 1),
    ("real-checkpoint overlap over the exact floor, attention-type medians, largest (8.5)", 8.5,
     lambda: max(load("exploratory/trap_exact_floor.json")["real"]["attention_type_medians"]), 1),
    ("A15 control peak locations over the panels' cells, lowest (0.25)", 0.25, lambda: min(r["ctrl_min"] for r in _ecdf_peak_rows()), 2),
    ("A15 control peak locations over the panels' cells, highest (0.65)", 0.65, lambda: max(r["ctrl_max"] for r in _ecdf_peak_rows()), 2),
    ("A15 control largest positive difference, cell medians over the panels' cells, smallest (0.016)", 0.016,
     lambda: min(_a15_panel_stats()["max_pos_medians"]), 3),
    ("A15 control largest positive difference, cell medians over the panels' cells, largest (0.093)", 0.093,
     lambda: max(_a15_panel_stats()["max_pos_medians"]), 3),
    ("A15 control largest positive difference / r/m over the panels' cells' replicates, smallest (0.59)", 0.59,
     lambda: min(_a15_panel_stats()["amplitude"]), 2),
    ("A15 control largest positive difference / r/m over the panels' cells' replicates, largest (0.76)", 0.76,
     lambda: max(_a15_panel_stats()["amplitude"]), 2),
    ("synthetic bottom overlap over the exact floor, rho = 0.8 (5.2)", 5.2, lambda: trap_over_floor("0.8"), 1),
    ("synthetic bottom overlap over the exact floor, rho = 0.95 (23)", 23, lambda: trap_over_floor("0.95"), 0),
    ("fixed-fraction bands", 18, lambda: ff_band("n"), None),
    ("fixed-fraction bands, trained minimum above the control maximum", 18, lambda: ff_band("separated"), None),
    ("fixed-fraction ratio, trained minimum over control maximum, smallest (1.32)", 1.32, lambda: min(ff_band("ratio")), 2),
    ("fixed-fraction ratio, trained minimum over control maximum, largest (6.14)", 6.14, lambda: max(ff_band("ratio")), 2),
    ("fixed-fraction ratio, abstract rounding, smallest (1.3)", 1.3, lambda: min(ff_band("ratio")), 1),
    ("fixed-fraction ratio, abstract rounding, largest (6.1)", 6.1, lambda: max(ff_band("ratio")), 1),
    ("fixed-fraction trained minimum by band, smallest (1.29)", 1.29, lambda: min(ff_band("tmin")), 2),
    ("fixed-fraction trained minimum by band, largest (33.23)", 33.23, lambda: max(ff_band("tmin")), 2),
    ("fixed-fraction largest control value per band over both families, smallest (printed 0.98)", 0.98,
     lambda: min(ff_band("cmax")), 2),
    ("fixed-fraction largest control value per band over both families, largest (printed 6.52)", 6.52,
     lambda: max(ff_band("cmax")), 2),
    ("H6 1B required", 92, lambda: h67("H6", "1b", "required"), None),
    ("H6 1.4B required", 137, lambda: h67("H6", "1.4b", "required"), None),
    ("H6 6.9B required", 183, lambda: h67("H6", "6.9b", "required"), None),
    ("trained best-case observations, Pythia-1B to 12B without 2.8B", 1296, lambda: len(_ext_trained()), None),
    ("Stage 1 best-case optima within the first grid step", 10, lambda: stage1_grid_edge("n"), None),
    ("of them, smallest best-case KS / threshold (3.26)", 3.26, lambda: stage1_grid_edge("min"), 2),
    ("of them, largest best-case KS / threshold (8.45)", 8.45, lambda: stage1_grid_edge("max"), 2),
]


def run_checks(checks=CHECKS):
    """[(name, printed, computed, ok)] for every check."""
    out = []
    for name, printed, fn, nd in checks:
        try:
            v = fn()
            ok = (int(v) == printed and float(v) == int(v)) if nd is None else round(float(v), nd) == round(printed, nd)
        except Exception as e:  # a missing file or key is a failure, not a crash
            v, ok = f"error: {e!r}", False
        out.append((name, printed, v, ok))
    return out


def paper_figures():
    """Every figure file \\includegraphics'd by the paper."""
    names = set()
    for f in [PAPER / "main.tex", *sorted((PAPER / "sections").glob("*.tex"))]:
        names |= set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", f.read_text()))
    return sorted(n if n.endswith(".pdf") else n + ".pdf" for n in names)


def unscripted_figures():
    produced = {o for outs in FIGURE_SCRIPTS.values() for o in outs}
    return [f for f in paper_figures() if f not in produced]


def run_figures():
    failed = []
    for script in FIGURE_SCRIPTS:
        r = subprocess.run([sys.executable, script], cwd=FIG_DIR, capture_output=True, text=True)
        print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {script}")
        if r.returncode != 0:
            failed.append(script)
            print(r.stderr[-2000:])
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="check numbers without regenerating figures")
    a = ap.parse_args(argv)
    bad = 0
    missing = unscripted_figures()
    for f in missing:
        print(f"FAIL figure in the paper with no script here: {f}")
    bad += len(missing)
    if not a.check_only:
        bad += len(run_figures())
    for name, printed, v, ok in run_checks():
        print(f"{'ok  ' if ok else 'FAIL'} {name}: paper {printed}, records {v}")
        bad += not ok
    print(f"{len(CHECKS)} numbers checked; {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

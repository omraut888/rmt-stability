# Fooled by Shared Noise: Pre-registered Random-Matrix Tests of Transformer Weights

Code, results and pre-registration for the paper *Fooled by Shared Noise: Pre-registered Random-Matrix Tests of Transformer Weights* (Om Raut, 2026).

Status: preprint; arXiv link coming soon. The PDF is in [`paper/main.pdf`](paper/main.pdf).

![Figure 1](docs/teaser.png)

*Figure 1. (a) Correlated noise raises the overlap of signal-free bottom directions far above the independent-noise floor, and the ρ-calibrated null tracks it. (b) Median bulk KS over its gate threshold for Pythia-70M, 160M and 410M crosses the regime gate early in training. (c) Pythia-160M: median perplexity increase by matrix type under bulk randomization and subspace-matched noise.*

## Key findings

- **Correlated-noise trap.** In synthetic tests, signal-free directions overlap at 5–22 times the independent-noise floor when checkpoint noise is correlated. A correlation-calibrated null accounts for this under Gaussian noise.
- **Calibration domain.** That null loses calibration under strongly heavy-tailed (Student-t₃) and structured (power-law bulk) noise, and a null built from the matrix's own residuals does not rescue it.
- **Trained weights fail the regime gate.** In Pythia, a majority of matrices fail the bulk-fit gate by 0.7% of training, and all but 1 of 9792 matrix–checkpoints fail from 5.6%, across 3 sizes and 10 seeds. In the main Pythia runs, all 504 late-training matrix–checkpoints fail even at the best-fitting noise scale. OLMo-1B fails in all 112 matrices at every trained checkpoint. The pre-registered persistence hypotheses H1–H3 are therefore withdrawn.
- **H5 not met.** Randomizing bulk orientation while keeping every singular value causes significantly more damage than subspace-matched noise in 24 of 72 Pythia-160M units, against 36 required.
- **A/A diagnostic.** Comparing two draws of the same intervention, the window-level bootstrap finds 35–41% of comparisons significant at p ≤ 0.01, against about 1% expected.

## Pre-registration

[`PREREGISTRATION.md`](PREREGISTRATION.md) was committed (`f8f7f7b`, 2026-10-02) before any real-model weights were read. It states the hypotheses, kill criteria and analysis rules. Eight dated amendments follow it. Each is appended without editing earlier text and opens by stating what had been read when it was written; the git history gives the chronology. Amendment 8 records that a registered secondary H5 dose-response was not run for 160M.

## Repository layout

```
src/rmt/          the instrument: MP fit, spiked-model theory, overlaps, rank, nulls, interventions
scripts/          analysis scripts, one per stage (validation, Stage 1, exploratory, H5)
scripts/figures/  figure and table scripts; read only the tracked results JSONs
tests/            pytest suite for src/rmt and the analysis scripts
results/          outputs; the tracked JSONs behind every number in the paper
configs/          frozen evaluation set for perplexity (eval.json)
paper/            LaTeX source, figures and the built PDF
docs/             README assets
```

## Setup

Python 3.10 or later (the results were produced with Python 3.11).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Building the paper needs a TeX distribution with `latexmk` (TeX Live 2026 was used).

## Reproducing the paper

Run the steps in order; each script writes its outputs under `results/`. Model checkpoints and the WikiText-103 test set download from Hugging Face on first use. Runtimes are the wall-clock times recorded on the machine used (an Apple-silicon Mac); the Hugging Face cache there held about 38 GB. `scripts/run_overnight.sh` is the sequential runner that was used; it logs each step to `results/overnight/`.

**1. Tests** (about 2 minutes)

```bash
python -m pytest -q
```

**2. Synthetic validation** (Section 4.5, Appendix B)

```bash
python scripts/validate_synthetic.py
python scripts/validate_rho.py
python scripts/validate_rho.py --top-window 2
python scripts/validate_heavy_tail.py                 # about 3 h
python scripts/validate_band_stability.py             # about 40 min
python scripts/validate_resampled_null.py --fixed-r   # about 3.5 h
python scripts/validate_resampled_null.py             # about 2.5 h
python scripts/rho_bias_experiments.py
```

**3. Stage 1: regime gates and trajectories** (Section 4.1)

```bash
python scripts/derive_regime_thresholds.py            # 160M shapes
python scripts/derive_regime_thresholds.py --shapes 512x512 512x2048 1024x1024 1024x4096 \
    --out regime_thresholds_70m_410m.json             # about 80 min
python scripts/download_checkpoints.py --model 160m   # likewise 70m, 410m
python scripts/stage1_gate_and_regime.py --model 160m # about 75 min
python scripts/stage1_gate_and_regime.py --model 70m --skip-c-if-ab-fail
python scripts/stage1_gate_and_regime.py --model 410m --skip-c-if-ab-fail
python scripts/regime_trajectory.py --model 160m      # likewise 70m, 410m; up to about 35 min each
python scripts/robustness_best_mp_fit.py
```

**4. Exploratory analyses** (Sections 4.1 and 4.5, Appendix E). PolyPythia and OLMo checkpoints are streamed: each is downloaded after a free-disk check, analyzed and deleted before the next.

```bash
python scripts/trap_real_data.py                      # about 5 min
python scripts/polypythia_regime.py                   # 162 checkpoints, about 6 h
python scripts/integrity_polypythia.py --seeds 3 4    # 410M seeds 3 and 4
python scripts/integrity_polypythia.py --seeds 6 --layers 0 12 18 23
python scripts/summary_polypythia_excl_restarts.py
python scripts/derive_regime_thresholds.py --shapes 2048x2048 2048x8192 \
    --out regime_thresholds_olmo_1b.json              # about 3 h
python scripts/olmo_regime.py                         # about 1.5 h
python scripts/olmo_checkpoint_hashes.py
python scripts/olmo_tensor_hashes.py --statistic-matches --scaled-copies
```

**5. H5** (Section 4.6, Appendix C). Evaluations ran on Apple MPS (`--device` overrides the default). A 160M checkpoint takes several hours (about 37 s per evaluation); `run_h5.py` is resumable.

```bash
python scripts/run_h5.py --model 70m --checkpoint step0
python scripts/run_h5.py --model 70m --checkpoint step143000 --secondary
python scripts/run_h5.py --model 160m --checkpoint step0
python scripts/run_h5.py --model 160m --checkpoint step143000
python scripts/analyze_h5.py
python scripts/h5_aa_diagnostic.py
python scripts/h5_draw_level.py
```

**6. Figures, tables and headline numbers** (from the tracked JSONs alone; no weights are read)

```bash
python scripts/reproduce_paper.py              # regenerate every figure and table, then check the numbers
python scripts/reproduce_paper.py --check-only # check the numbers only
```

`reproduce_paper.py` runs every figure and table script in `scripts/figures/` (listed in `FIGURE_SCRIPTS`),
checks that every figure the paper includes has a script, and recomputes each headline number quoted in the
paper from its results file (the `CHECKS` manifest: the number as printed, the file it comes from, and its
rounding). It exits non-zero on any failed script, unscripted figure or mismatched number.
`tests/test_reproduce_paper.py` runs the same checks. Regenerated PDFs differ from the committed ones only
in their embedded timestamps.

The initialization ratios quoted in Section 4.4 come from configuration, not weights:
`python scripts/init_scales.py --force` rewrites `results/extension/init_scales.json` from the Pythia
configs and GPT-NeoX v1.0 sources vendored in `configs/pythia_init/` (provenance in its `SOURCES.md`).

**A17 (declared, not yet run): detected-rank-matched controls.** `scripts/a17.py` implements Amendment 17:
`sweep` and `confirm` per control cell (cells 0–23 on a Mac, the twelve 5120 cells with
`scripts/slurm/a17_control.sbatch`), `trained` per model (160M locally, 1B, 1.4B and 12B with
`scripts/slurm/a17_trained.sbatch`, from the extension's `ext_<m>_<step>_full.json`), and `summary`.
`python scripts/a17.py targets` checks the A17.2 targets against the committed records.

**7. The PDF**

```bash
cd paper && latexmk -pdf main.tex
```

## Results files

Every number in the paper comes from a tracked JSON under `results/`:

- `results/synthetic/`: synthetic validation and the regime-gate thresholds
- `results/stage1/`: Stage 1 gate, trajectory and best-case summaries (`summary_*.json`)
- `results/exploratory/`: the real-data trap, PolyPythia, OLMo and checkpoint-integrity results
- `results/h5/`: H5 analysis records, the A/A diagnostic and the draw-level reanalysis

Full per-matrix records and raw H5 evaluation files are regenerated by the scripts and are not tracked (see `.gitignore`).

## Citation

```bibtex
% arXiv identifier to be added after posting
@misc{raut2026fooled,
  title  = {Fooled by Shared Noise: Pre-registered Random-Matrix Tests of Transformer Weights},
  author = {Raut, Om},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/omraut888/rmt-stability}
}
```

## License

The code is released under the MIT License; see [`LICENSE`](LICENSE).

## Contact

Om Raut, omraut0888@gmail.com

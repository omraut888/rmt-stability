# What a Spiked Random-Matrix Test Can and Cannot Show About Transformer Weights

Code, results and pre-registration for the paper *What a Spiked Random-Matrix Test Can and Cannot Show About Transformer Weights* (Om Raut, 2026).

Status: preprint; arXiv link coming soon.

![Overview](docs/teaser.png)

*Overview figure (not one of the paper's figures). (a) Correlated noise raises the overlap of signal-free bottom directions far above the independent-noise baseline, and the ρ-calibrated null tracks it. (b) Median bulk KS over its threshold for Pythia-70M, 160M and 410M crosses the bulk-fit threshold early in training. (c) Pythia-160M: median perplexity increase by matrix type under bulk randomization and subspace-matched noise.*

## Key findings

- **The test rejects Gaussian controls too.** A simulation-calibrated test of whether a matrix's bulk spectrum fits one low-rank spiked reference, Gaussian noise plus six spikes, rejects all 3600 Gaussian control matrices whose planted ranks were set by the outlier counts of trained matrices (36 cells of 100 draws). A rejection therefore shows that the six-spike reference does not fit, not that the background is non-Gaussian, and it does not identify the signal rank.
- **Trained weights are rejected.** All 504 late-training matrix–checkpoints of the three main Pythia runs (70M to 410M) are rejected, even after a bounded search over the noise scale; so are all but 1 of 9792 from step 8000 onward across 30 Pythia runs (3 sizes × 10 seeds), and all 112 matrices at both trained checkpoints of one OLMo-1B run. The pre-registered persistence hypotheses H1–H3 are therefore withdrawn.
- **Larger models.** For Pythia-1B to 12B (one run each), the pre-registered criterion that at least 95% of matrices are rejected late in training (H6) was met under the amended integrity rule in 4 of 5 models, the minimum required; a first-draft integrity rule, described in Amendment 9.10.2 but never committed separately, would have made the criterion unmeetable (at most 3 of 5). The prediction that a majority is rejected by step 1000 (H7) did not meet the registered criterion (2 of 5 models, 4 required).
- **Where trained weights differ from the controls** (descriptive analyses, declared before they were computed). With the bulk fixed at retained fractions from 0.5 to 0.9, none of 1056 trained matrix–checkpoints (four runs) passes at any fraction, and in each of 18 shape-and-rank bands the smallest trained statistic is 1.3 to 6.1 times the largest control value (ten control draws per cell).
- **Correlated-noise trap (in simulations).** Shared noise between checkpoints raises the overlap of signal-free directions to 5–23 times the independent-noise baseline. A correlation-calibrated null accounts for this under Gaussian noise; it loses calibration under strongly heavy-tailed (Student-t₃) and structured (power-law bulk) noise, and its full plug-in calibration is untested.
- **H5 did not meet the registered criterion.** A weight intervention that keeps every singular value flagged 24 of 72 units in one Pythia-160M run, against 36 required. Its window-level bootstrap tests the realized intervention draws, not the kind of intervention: comparing two draws of the same intervention, it finds 35–41% of comparisons significant at p ≤ 0.01, against about 1% expected.

## Pre-registration

[`PREREGISTRATION.md`](PREREGISTRATION.md) was committed (`f8f7f7b`, 2026-10-02) before any real-model weights were read. It states the hypotheses, kill criteria and analysis rules. Twenty-five dated amendments follow it. Each is appended without editing earlier text and opens by stating what had been read when it was written; the git history gives the chronology. Amendment 22 records that the critiques the earlier amendments call referee reports or external reviews were AI-generated with ChatGPT and Claude, not human peer reviews; the one archived critique is in [`docs/ai_critiques/`](docs/ai_critiques/). Amendment 23 records that the first A17 control sweep began about 10 seconds before Amendment 18 was committed; A18 changed nothing in the procedure, and the trained-side runs it governs began afterward. Amendment 24 records that a smoke test, including a control sweep and the Pythia-160M trained-side extraction, ran before A18; it was not committed and none of its output is used, and the start of the recorded 160M trained-side run can be dated only from a file outside the repository. The paper's statements about A18's timing refer to the recorded runs. Amendment 25 corrects A24's count of the committed Mac A17 records: there are 49 (24 sweeps, 24 confirmations and the 160M trained record), not 48, all byte-identical to the recorded outputs.

## Repository layout

```
src/rmt/          the instrument: MP fit, spiked-model theory, overlaps, rank, nulls, interventions
scripts/          analysis scripts, one per stage (validation, Stage 1, exploratory, H5)
scripts/figures/  figure and table scripts; read only the tracked results JSONs
tests/            pytest suite for src/rmt and the analysis scripts
results/          outputs; the tracked JSONs behind every number in the paper
configs/          frozen evaluation set for perplexity (eval.json)
paper/            LaTeX source and figures (the PDF is built in step 7)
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

**2. Synthetic validation** (Section 4.4, Appendix B)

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

**4. Exploratory analyses** (Sections 4.1 and 4.4, Appendix E). PolyPythia and OLMo checkpoints are streamed: each is downloaded after a free-disk check, analyzed and deleted before the next.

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

**5. H5** (Section 4.5, Appendix C). Evaluations ran on Apple MPS (`--device` overrides the default). A 160M checkpoint takes several hours (about 37 s per evaluation); `run_h5.py` is resumable.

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

The initialization ratios quoted in Section 4.3 come from configuration, not weights:
`python scripts/init_scales.py --force` rewrites `results/extension/init_scales.json` from the Pythia
configs and GPT-NeoX v1.0 sources vendored in `configs/pythia_init/` (provenance in its `SOURCES.md`).

**A17: detected-rank-matched controls.** `scripts/a17.py` implements Amendment 17:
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
- `results/extension/`: the extension to Pythia-1B to 12B and early OLMo (`ext_*`, `olmo_early_*`, H6/H7, integrity and hash audits, provenance, initialization scales), the Gaussian controls and descriptive analyses (`a11_*`, `a17_*`, `a20_descriptive.json`) and the cluster logs

Full per-matrix records and raw H5 evaluation files are regenerated by the scripts and are not tracked (see `.gitignore`).

## Citation

```bibtex
% arXiv identifier to be added after posting
@misc{raut2026fooled,
  title  = {What a Spiked Random-Matrix Test Can and Cannot Show About Transformer Weights},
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

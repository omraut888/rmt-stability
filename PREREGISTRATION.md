# Pre-registration — Out-of-Sample Spectral Stability in Transformer Weights

**Working title:** *Signal or Sample Noise? Out-of-Sample Eigenvector Stability as a Test of Learned Structure in Transformers*
**Author:** Om Raut
**Status:** Stage 0 instrument ported to the `rmt` package and revalidated on synthetic data (October 2, 2026), including a fix for a downward bias in ρ̂. Stage 1 has not started. No real-model results exist yet.
**Commit this file before running Stage 2.** The git timestamp is the evidence that hypotheses and kill criteria preceded the data.

---

## 1. Positioning: what is already known, and the gap

| Established | Source |
|---|---|
| Spectral *shape* (heavy-tail exponent α) predicts layerwise prunability in LLMs | Lu et al., *AlphaPruning*, NeurIPS 2024 |
| Init weights match RMT; trained transformer weights deviate in layer-type-specific ways | Staats, Thamm & Rosenow, arXiv:2410.17770; Thamm et al., arXiv:2203.14661 |
| Removing *small* singular values raises perplexity — "bulk = noise" is false for LLMs | Staats et al., arXiv:2410.17770 |
| Heavy-tail metrics are biased by matrix aspect ratio | FARMS, arXiv:2506.06280 |
| Top singular vectors stabilise before training ends | Yunis et al., 2024, *spectral dynamics of weights* |
| Leading singular vectors stay stable under fine-tuning | arXiv:2605.07302 |
| Normalised singular-value spectrum stabilises early in pre-training | arXiv:2605.26489 |
| Spiked-model (BGN) theory applied to LoRA updates | arXiv:2607.23711 |

**Gap.** Prior work either measures spectral *shape* at a single checkpoint, or reports that singular vectors are "stable" without a null for how stable noise would look. No one has tested stability **against a calibrated null that accounts for the strong noise correlation between checkpoints of one training run**, and then asked whether stability-in-excess-of-null predicts functional importance better than spectral shape does.

Quantitative finance has handled exactly this problem for decades. A factor is trusted when its eigenvector survives out of sample, judged against what estimation noise alone would produce (Laloux et al. 1999; Plerou et al. 1999; Bun, Allez, Bouchaud & Potters, arXiv:1502.06736; Potters & Bouchaud 2021). This project brings that discipline to transformer weights.

## 2. The instrument (built, validated)

The noise model is Y = X + (σ/√n)·Z, where Y is m×n with m ≤ n and β = m/n. It uses the Benaych-Georges & Nadakuditi (2012) and Gavish & Donoho (2017) conventions.

**Noise level.** σ̂ comes from the median singular value (Gavish–Donoho).

**Edge.** The MP edge (1+√β)², plus a Tracy–Widom 99% margin (Johnstone 2001). The TW margin is exact only for Gaussian noise, so it is reported as a heuristic.

**Signal strength.** Each outlier's signal strength x̂ is obtained by inverting the BBP map. Its theoretical overlap with the true direction is c²(x̂).

**Noise correlation ρ̂.** Measured between checkpoints as the entrywise correlation of the two-sided residuals. Both matrices have the same subspace removed: the union of the two matrices' top-r singular subspaces (up to 2r directions per side). Removing each matrix's own subspace instead biases ρ̂ low (§8, entry 6).

**Null.** A parametric null: plant the estimated x̂ in noise with the measured ρ̂, then simulate the distribution of top-direction overlaps and bottom-direction windowed overlaps. Top-direction overlap below the null band suggests the direction rotated more than noise explains (drift or learning). Individual below-band results can also happen by chance, about 2.5% of the time under a correct null. So rotation is claimed from the continuous stability score and from the below-band fraction tested against 2.5% (§5), not from single directions. Top-direction overlap above the band is not a finding, and individual above-band results are not interpreted. Only a significant excess of them in a model triggers a recheck of the null model (§5). Bottom-direction overlap above the null's 97.5% value is what H3 tests.

**Synthetic validation results.** All matrices are m×n = 768×3072, the shape of Pythia-160M's `mlp.dense_h_to_4h`. Two scripts produce the numbers below:
- `scripts/validate_synthetic.py`: one data seed. The spike results use 20 repetitions and the cross-copy results 10.
- `scripts/validate_rho.py`: union ρ̂, data seeds 0, 1 and 2, 100 null trials, and separate random streams for data and null. Spikes x = 3.0 / 2.0 / 1.5 / 1.2 / 1.0 / 0.85.

- **σ̂ and MP fit** (`validate_synthetic.py`). On pure noise, σ̂ relative error is 0.10% and KS distance to MP is 0.0045. The largest eigenvalue is 2.2456, against an MP edge of 2.2500 and a TW99 threshold of 2.2702.
- **Spike theory** (`validate_synthetic.py`). For x = 3.0 / 2.0 / 1.5 / 1.2 / 1.0 / 0.85:
  - Observed singular values are 3.193 / 2.302 / 1.893 / 1.684 / 1.573 / 1.517, against predicted 3.206 / 2.305 / 1.900 / 1.692 / 1.581 / 1.523.
  - Inverting the BBP map recovers x̂ = 2.986 / 1.996 / 1.491 / 1.186 / 0.983 / 0.828.
  - Empirical c² is 0.970 / 0.926 / 0.855 / 0.743 / 0.579 / 0.370, against predicted 0.970 / 0.926 / 0.856 / 0.749 / 0.600 / 0.387. The shortfall grows near the BBP threshold (0.707).
  - A spike below the threshold (x = 0.6) has empirical c² 0.041, against a prediction of 0.
- **Independent copies** (`validate_synthetic.py`, ρ = 0). Well above threshold, cross-copy overlap matches c²_a·c²_b: 0.941 / 0.859 / 0.731 observed vs 0.941 / 0.858 / 0.732 predicted for x = 3.0 / 2.0 / 1.5. Near the threshold it falls short: 0.553 / 0.319 / 0.127 vs 0.562 / 0.360 / 0.150 for x = 1.2 / 1.0 / 0.85. The shortfall is finite-size. It matches the product of the empirical single-copy c² (0.552 / 0.335 / 0.137).
- **ρ recovery** (`validate_rho.py`). Across 15 runs (3 seeds × ρ ∈ {0, 0.3, 0.5, 0.8, 0.95}), ρ̂ is within 0.0012 of ρ. The mean error per ρ is +0.0006 / −0.0006 / +0.0001 / −0.0005 / −0.0002.
- **Null coverage** (`validate_rho.py`, 100 null trials). The null's 95% band for top-direction overlap contains the observed value in 84 of 90 cases (0.93), and in 0.89 to 1.00 at each ρ. Of the 6 misses, 4 are below the band and 2 above. An occasional result above the band therefore happens by chance even when the null model is right (see the above-band rule in §5).
- **Weak bulk signal** (`validate_synthetic.py`). Bulk-vector overlap (directions 200 to 600, w = 2) is a weak detector of noise correlation: 0.0072 at ρ = 0.5 and 0.0208 at ρ = 0.9, against a 0.0065 floor. This is why ρ is measured directly.
- **The trap** (`validate_rho.py`, mean over 3 seeds). Information-free bottom directions (bottom 40, w = 2) overlap well above the iid floor of 0.0065 once the noise is correlated:
  - At ρ = 0.8: 0.0332, 5.1× the floor. The null predicts 0.0345 (97.5% value 0.0414).
  - At ρ = 0.95: 0.1452, 22× the floor. The null predicts 0.1387 (97.5% value 0.1641).

  The ρ-calibrated null absorbs this. In none of the 15 runs does observed bottom overlap exceed the null's 97.5% value. **Any claim that small singular directions are "stable" must clear the ρ-null, not the iid floor.**

## 3. Hypotheses and kill criteria

**Stability residual.** For direction *i* between checkpoints *t* and *T*, s_i = observed overlap − null mean, in units of the null's spread.

**H1 (primary, direction level).** Among outlier directions, s_i predicts the perplexity cost of ablating that rank-1 component (σ_i u_i v_iᵀ) *beyond* what log σ_i alone predicts.
- Test: partial Spearman correlation of s_i with Δperplexity, controlling for log σ_i, with cluster bootstrap over layers.
- **Kill:** the partial correlation's 95% CI includes 0 in ≥ 2 of 3 model sizes.

**H2 (primary, layer level, head-to-head).** A layer-aggregated stability score predicts per-layer pruning sensitivity better than (a) AlphaPruning's α and (b) MP-KS distance.
- Test: compare Spearman correlations with a bootstrap difference test. As an allocator, use stability scores to set layerwise sparsity under the same base pruner at matched global sparsity, against AlphaPruning's allocation.
- **Kill:** no significant improvement over α. That gets reported as a null result, not dropped.

**H3 (two-sided, reconciliation).** Do bottom-spectrum directions show stability beyond the ρ-null? Both outcomes are informative.
- If yes, this gives a mechanism for Staats et al.'s small-singular-value finding.
- If no, their effect needs an explanation other than learned stable structure, for example alignment with the activation distribution.
- No directional prediction is made.

**H4 (exploratory, labelled as such).** The finance result that optimal shrinkage beats hard clipping transfers: Gavish–Donoho / OptShrink shrinkage vs hard rank truncation at matched rank, compared on perplexity.

## 4. Design

**Models.** Pythia 70M / 160M / 410M (and 1B if compute allows). All share the same public checkpoint schedule (Biderman et al. 2023).

**Checkpoints.** step0, 1000, 8000, 36000, 72000, 143000.

**Matrices.** All four per block. Fused QKV is split into Q, K, V before any per-type claim.

**Evaluation.** Perplexity on a fixed held-out set, frozen before Stage 2 (dataset, split, sequence length, number of windows all specified in the Stage 1 commit).

**Ablation sampling.** Per matrix: the top 40 directions, 40 sampled bulk directions, and the bottom 40. Layers are sampled if compute requires it. The sampling rule is fixed before any perplexity is computed.

## 5. Analysis rules (fixed now)

- Spearman correlations throughout, with cluster bootstrap by layer (10,000 resamples).
- Benjamini–Hochberg FDR at q = 0.05 across all matrix types × models.
- At least 100 null trials per comparison. Seeds are logged.
- Sensitivity analysis over window w ∈ {0, 1, 2, 5} and checkpoint pairing. The headline uses w = 2 and pairs (72000, 143000), fixed in advance.
- Every test run gets reported, including failures.
- Under a correct null, about 2.5% of top-direction comparisons fall above the 95% band by chance. For each model, the observed above-band fraction is tested against 2.5% with a one-sided binomial test (α = 0.01). Only a significant excess triggers a recheck of the null model. Individual above-band results are not interpreted.
- Likewise, about 2.5% of top-direction comparisons fall below the 95% band by chance. For each model, the observed below-band fraction is tested against 2.5% with a one-sided binomial test (α = 0.01). Rotation is claimed from this test and from the continuous stability score, not from individual below-band directions.
- Every null comparison is repeated three more times: with ρ̂ + 0.005, and with ρ̂ re-estimated at r − 2 (at least 0) and r + 2. A claim of stability beyond the null must hold in all of them. ρ̂ + 0.005 is the main guard, because ρ̂ is biased low and a low ρ̂ makes the null easier to beat (§8, entries 6 and 7). r − 2 biases ρ̂ up and r + 2 biases it down, so the pair brackets the error from choosing r.

## 6. Threats to validity

**Non-Gaussian, heteroscedastic noise.** This is guarded by the Stage-0 gate (init must fit MP, with KS < 0.02 and 0 outliers above TW99) and by the entry-shuffle control.

**Signal drift between checkpoints vs noise.** The null assumes a fixed signal. Overlap below the band is interpreted as rotation, not failure.

**Aspect-ratio effects.** The β-aware normalisation addresses these, and per-shape results are reported separately.

**A single model family.** Generalisation beyond Pythia is not claimed.

**Perplexity on one dataset.** This is a narrow notion of importance, and is stated as a limitation.

## 7. Stages

| Stage | Content | Target |
|---|---|---|
| 0 | Instrument + synthetic validation | done |
| 1 | Real run: Pythia-160M, one layer, all checkpoints. Pass the gate; freeze eval set | week of Oct 5 |
| 2 | All matrices, 3 model sizes: spectral + stability tables | Oct 12–25 |
| 3 | Ablations: H1, H3 | Oct 26 – Nov 8 |
| 4 | Head-to-head vs AlphaPruning: H2; H4 if time | Nov 9–22 |
| 5 | Write-up, figures, code release; arXiv endorsement lined up in parallel | Nov 23 – Dec 6 |

## 8. Decision log

*(Keep adding to this. It becomes the Methods section and the interview story.)*

1. **Rejected the original "MP deviation predicts prunability" framing.** AlphaPruning and Staats et al. already cover it, and Staats et al. contradict its core assumption.
2. **Stability over shape.** This comes from the finance practice of out-of-sample validation of factors.
3. **ρ measured directly.** Synthetic tests showed bulk overlap cannot detect moderate noise correlation.
4. **Bottom-spectrum claims require the ρ-null.** A synthetic run showed correlated noise alone produces 6× "stability." (6× in the original pipeline dry run; 5.1× in the reproducible three-seed validation, see §2.)
5. **Instrument first.** The init-checkpoint MP fit is a hard gate before any result is interpreted.
6. **Union-subspace residuals for ρ̂.** The original estimator, where each copy removed its own top-r subspace, was biased low: −0.0007 to −0.0020 with the same signal in both copies, up to −0.0047 when the signal rotated between copies, and up to −0.0129 when r was over-selected (6 true spikes, r = 12). The cause is that each copy removed a subspace partly fitted to its own noise. A controlled check isolated this: removing the true signal subspace from both copies gave no measurable bias (at most 0.0001 in size, within one standard error, at all four ρ). Three fixes were compared (own; shared, the top-r of Ya + Yb; union of both copies' top-r) across same-signal, rotated-signal (squared overlap 0.7) and over-selected-r scenarios at ρ ∈ {0.3, 0.5, 0.8, 0.95}, 12 repetitions each. Union was adopted: it was least biased under rotation (−0.0005 to −0.0011), the case the study targets. Shared was slightly less biased than union without rotation at ρ ≥ 0.5, but it leaves signal in the residuals when directions rotate. Numbers from `scripts/rho_bias_experiments.py` (labels E6a to E6f).
7. **Sensitivity runs for ρ̂ and r.** Union still leaves a small negative bias: −0.0005 to −0.0011 under rotation, and up to −0.0032 with r over-selected. A low ρ̂ lowers the null's bottom-direction threshold, so the bias favours false stability claims. Checked at ρ = 0.8 with 6 spikes and 100 trials: a ρ̂ 0.005 too low lowers the 97.5% threshold by 3.1% (0.0428 to 0.0415). Under-selecting r errs the other way. With 6 true spikes and r = 4, ρ̂ was biased up by 0.0010 at ρ = 0.5 and by 0.0002 at ρ = 0.8, because the two weakest spikes stay in the residuals. This was tested only with weak leftover spikes (x = 1.0 and 0.85); stronger leftover spikes are untested. So every null comparison also gets a sensitivity run at ρ̂ + 0.005 and at r ± 2 (§5). Numbers from `scripts/rho_bias_experiments.py` (labels E6e, E7a to E7c).
8. **Reproducibility rule.** Every number reported in this document or the paper must be reproducible from a committed script. The original trap figure (0.038 vs 0.040) came from an unreproducible run and was replaced with the three-seed validation output.

---

## Amendment 1 — October 26, 2026

Everything above this line is the original pre-registration and is unchanged. This amendment records the Stage 1b and Stage 1c synthetic results and the decisions they led to. No real-model weights had been read when it was written: Pythia-160M checkpoints were downloaded but not loaded, and the matrix shapes below come from `config.json` alone. Every number cites the committed script that produced it and its committed output JSON in `results/synthetic/`.

All coverage figures below use the design of `validate_rho.py`: 6 spikes (x = 3.0 / 2.0 / 1.5 / 1.2 / 1.0 / 0.85) × 5 values of ρ (0, 0.3, 0.5, 0.8, 0.95) × 3 data seeds = 90 comparisons, with 100 null trials each. Coverage is the share of the 90 observed top-direction overlaps inside the null's 95% band, given with a 95% Wilson CI. All Stage 1b and Stage 1c runs compared the diagonal overlap (top_window = 0) on both the observed and the null side.

### A1.1 Stage 1b: the Gaussian null under non-Gaussian noise

Script `scripts/validate_heavy_tail.py`, output `validate_heavy_tail.json`. The noise was replaced (all scaled to entry variance 1/n), the parametric Gaussian null was left unchanged, and r was fixed at the true rank 6. "Noise > TW99" is the mean number of singular values of the pure-noise matrix above the Gaussian TW99 threshold (15 matrices per condition).

| Condition | m × n | Coverage | Wilson 95% | Below / above band | Noise > TW99 |
|---|---|---|---|---|---|
| Gaussian | 768 × 3072 | 84/90 (0.933) | [0.862, 0.969] | 4 / 2 | 0.00 |
| t₅ | 768 × 3072 | 80/90 (0.889) | [0.807, 0.939] | 9 / 1 | 0.07 |
| t₃ | 768 × 3072 | 8/90 (0.089) | [0.046, 0.166] | 63 / 19 | 11.27 |
| power-law bulk (s_i ∝ i^−0.25) | 768 × 3072 | 2/90 (0.022) | [0.006, 0.077] | 77 / 11 | 39.00 |
| Gaussian, square | 768 × 768 | 83/90 (0.922) | [0.848, 0.962] | 3 / 4 | 0.00 |
| t₃, square | 768 × 768 | 26/90 (0.289) | [0.205, 0.390] | 47 / 17 | 7.40 |

**r inflation.** With Gaussian noise no pure-noise singular value crossed TW99. Under t₃, about 11 per matrix did (7 at the square shape), and under the power-law bulk 39 did. TW99 would therefore count noise directions as signal in those regimes.

**Band stability** (`scripts/validate_band_stability.py`, output `validate_band_stability.json`). These runs use Gaussian noise, ρ = 0.8 and seeds 0 to 2, and compare 100 against 500 null trials. Across spikes, the mean change in a band limit was at most 0.098 of the 500-trial band width (lower limit, x = 1.5). None of the 18 inside/outside decisions changed (coverage 18/18 at both trial counts). 100 null trials are therefore enough.

### A1.2 Stage 1c: a resampled null

Script `scripts/validate_resampled_null.py`, with the same conditions, seeds and data draws as Stage 1b. The band comes from `rmt.null.resampled_cross_overlap_null`, which builds the noise from the observed union residuals rather than from Gaussian noise. Each trial applies a shared row and column permutation to both copies and plants spikes along random shared directions. The script ran twice:
- **Fixed r** (`--fixed-r`, output `validate_resampled_null_fixed_r.json`): r = 6, which tests the null alone.
- **Parallel analysis** (output `validate_resampled_null.json`): r chosen per pair by `rmt.rank.parallel_analysis_rank`, with 20 entry shuffles, the 0.99 quantile and the maximum over the two copies. This tests the full pipeline.

| Condition | Fixed r: coverage | Wilson 95% | Below / above | PA: coverage | Wilson 95% | Below / above | PA r on data (pure noise) |
|---|---|---|---|---|---|---|---|
| Gaussian | 84/90 (0.933) | [0.862, 0.969] | 5 / 1 | 86/90 (0.956) | [0.891, 0.983] | 3 / 1 | 5.67 (0.00) |
| t₅ | 80/90 (0.889) | [0.807, 0.939] | 10 / 0 | 79/90 (0.878) | [0.794, 0.930] | 11 / 0 | 5.47 (0.07) |
| t₃ | 31/90 (0.344) | [0.254, 0.447] | 37 / 22 | 49/90 (0.544) | [0.442, 0.643] | 27 / 14 | 1.33 (0.07) |
| power-law | 39/90 (0.433) | [0.336, 0.536] | 22 / 29 | 19/90 (0.211) | [0.140, 0.306] | 58 / 13 | 40.73 (39.00) |
| Gaussian, square | 83/90 (0.922) | [0.848, 0.962] | 5 / 2 | 83/90 (0.922) | [0.848, 0.962] | 5 / 2 | 3.80 (0.00) |
| t₃, square | 34/90 (0.378) | [0.285, 0.481] | 38 / 18 | 64/90 (0.711) | [0.610, 0.795] | 22 / 4 | 1.13 (0.07) |

In the t₃ and power-law rows of the parallel-analysis run, r was far from 6, so those rows do not test the null at the true rank.

**Conclusion.** Under noise with an infinite fourth moment (t₃) or structured noise (the power-law bulk), the top singular directions are dominated by noise outliers. Three results show this:
- Many pure-noise singular values exceed TW99 (A1.1).
- Under t₃, the parallel-analysis edge from entry-shuffled copies lies above all but about one of the observed outliers, so parallel analysis keeps r ≈ 1 (1.33, and 1.13 at the square shape).
- A null built from the matrix's own noise also fails: fixed-r coverage is 31/90 for t₃, 39/90 for power-law and 34/90 for square t₃.

The spiked-model null is therefore outside its domain in these regimes. **This is a scope condition, not a defect of the null.** It is handled by the regime gate (A1.5), not by changing the null.

**t₅.** t₅ has a finite fourth moment. Its coverage is slightly low under all three runs (80, 80 and 79 of 90), and the misses are systematically below the band: 9 of 10, 10 of 10 and 11 of 11. Under a correct null each run would expect about 2.25 below-band misses.

### A1.3 Fallback trigger

The fallback trigger, top-direction coverage ≤ 81/90, was proposed before Stage 1b was run, but it is committed to this document only now, after Stage 1b and 1c were seen. By the Stage 1b Gaussian-null results it is met under t₅ (80/90), t₃, the power-law bulk and square t₃. It is not met under Gaussian (84/90) or square Gaussian (83/90) noise. The fallback action is exclusion. No alternative null is adopted. Matrices that fail the regime gate (A1.5) are excluded from the confirmatory tests and reported.

### A1.4 Decisions

1. **Null.** The parametric Gaussian null of §2 stays primary. The resampled null (`resampled_cross_overlap_null`) is a robustness check.
2. **Rank.** TW99 (§2) stays the rank rule. Parallel analysis (`parallel_analysis_rank`) is added as a sensitivity run.
3. **ρ̂ sensitivity.** This becomes two-sided at ρ̂ ± 0.01, replacing the one-sided ρ̂ + 0.005 of §5. The r ± 2 runs are unchanged.
4. **Null parity.** The null's top-direction statistic uses the same window as the observed side (top_window = w), so both sides compare the same windowed overlap. The Stage 1b and 1c coverage figures above were measured at w = 0 on both sides. The w = 2 case was validated with `scripts/validate_rho.py --top-window 2` (Gaussian noise, 768 × 3072, 100 null trials, seeds 0 to 2; output `synthetic_validation_rho_w2.json`). Its coverage was 82/90 (0.911), Wilson 95% CI [0.834, 0.954], with 3 misses below the band and 5 above (printed by `validate_rho.py --summarize`). **Rule:** the headline analysis uses w = 2 only if this coverage is ≥ 82/90; otherwise it falls back to w = 0. 82/90 meets the threshold exactly, so the headline analysis uses w = 2.
5. **Stability residual.** The spread in s_i (§3) is the standard deviation of the null trials.
6. **Framing.** The study tests persistence against a calibrated null. Out-of-sample factor validation in finance (§1) is motivation only. No equivalence to finance practice is claimed.
7. **Coverage intervals.** Coverage is reported with Wilson 95% CIs.

### A1.5 Regime gate

The gate is applied to every trained matrix before any persistence statistic is computed. A matrix must pass all three criteria:

- **(a) Bulk fit.** σ is estimated from the median singular value. The squared normalised singular values at or below TW99 form the bulk. Its KS distance to MP(β) must be at or below the shape's threshold. Statistic: `bulk_ks` in `scripts/derive_regime_thresholds.py`.
- **(b) Delocalised bulk vector.** The statistic is max(m·Σu⁴, n·Σv⁴) for the left and right singular vectors of the largest bulk singular value, meaning the first one at or below the TW99 edge after the normalisation in (a). It is scaled so that a delocalised vector gives about 3. It must fall within the noise range consistent with delocalisation, meaning at or below the shape's threshold; the test is one-sided. Top singular vectors of trained transformers can be legitimately localised (outlier features, massive activations), so the regime test must target noise directions. Statistic: `bulk_ipr` in the same script.
- **(c) Matched-noise calibration.** Synthetic noise is built by iid resampling of the residual entries of that matrix type, and spikes are planted in it. Over the 90-comparison design above, the primary parametric Gaussian null must reach coverage ≥ 82/90.

**Thresholds for (a) and (b).** These were to be derived by `scripts/derive_regime_thresholds.py` before any real-model run. Each is the 99th percentile of the statistic under pure Gaussian noise plus the 6 spikes above (1000 simulated matrices per shape), at each oriented matrix shape in Pythia-160M. The 768 × 768 shape covers Q, K and V after splitting query_key_value, plus attention.dense. The 768 × 3072 shape covers mlp.dense_h_to_4h (transposed) and mlp.dense_4h_to_h. Output: `regime_thresholds.json`.

| Shape | (a) KS threshold | 95% CI | (b) bulk IPR threshold | 95% CI |
|---|---|---|---|---|
| 768 × 768 | 0.00885 | [0.00856, 0.00945] | 3.499 | [3.441, 3.629] |
| 768 × 3072 | 0.01025 | [0.01011, 0.01107] | 3.428 | [3.388, 3.562] |

Matrices that fail any criterion are excluded from H1 and H2 and reported separately. If more than half the matrices of a model fail, confirmatory claims for that model are withdrawn and the failure is reported as a primary finding.

### A1.6 Hypotheses

- **H4 is dropped.**
- **H1** is confirmatory on outlier directions only. Results for other directions, if reported, are exploratory.
- **H2.** The layer score is the mean stability residual over the layer's outlier directions. Pruning sensitivity is the change in perplexity under 50% unstructured magnitude pruning of one layer at a time.

---

## Amendment 2 — October 27, 2026

Everything above this line, including Amendment 1, is unchanged. This amendment records the Stage 1 outcome for Pythia-160M and its consequence under A1.5. It also declares the analyses that follow as exploratory and descriptive, before any of them is run.

**What had been read when this was written.**
- Pythia-160M at step0, step72000 and step143000 (Stage 1, all 12 layers).
- Pythia-160M layer 0 at all six checkpoints of §4: the smoke test of `scripts/regime_trajectory.py`. Those outputs were deleted and are not used.
- Pythia-70M step0 layer 0: loaded once to check the loader's matrix shapes. No statistic was computed.
- No Pythia-410M weights.
No cross-checkpoint overlap, persistence statistic, stability residual, perplexity or ablation has been computed on real weights.

### A2.1 Stage 1 outcome (Pythia-160M)

Script `scripts/stage1_gate_and_regime.py` (default arguments; 100 null trials, seeds 0 to 2, top_window = 2). The full record is not committed. Its summary, `results/stage1/summary_160m.json`, is committed; it holds the table below and the per-matrix statistics, and was written by `stage1_gate_and_regime.py --summarize`. The run was started twice, at 00:26 and 02:10, and the two copies ran concurrently. Both printed identical summary tables, and the record comes from the second.

Entries are pass counts out of 12 layers. (c) is one test per matrix type, on step143000 residuals, and counts out of 90 comparisons.

| Type | Step-0 gate | (a) 72k | (b) 72k | (a)+(b) 72k | (a) 143k | (b) 143k | (a)+(b) 143k | (c) coverage | Wilson 95% | Below / above |
|---|---|---|---|---|---|---|---|---|---|---|
| Q | 12/12 | 0 | 2 | 0 | 0 | 0 | 0 | 82/90 pass | [0.834, 0.954] | 3 / 5 |
| K | 12/12 | 0 | 1 | 0 | 0 | 1 | 0 | 87/90 pass | [0.907, 0.989] | 1 / 2 |
| V | 12/12 | 0 | 4 | 0 | 0 | 1 | 0 | 86/90 pass | [0.891, 0.983] | 0 / 4 |
| attention.dense | 11/12 | 0 | 5 | 0 | 0 | 5 | 0 | 83/90 pass | [0.848, 0.962] | 3 / 4 |
| mlp.dense_h_to_4h | 12/12 | 0 | 6 | 0 | 0 | 6 | 0 | 80/90 FAIL | [0.807, 0.939] | 6 / 4 |
| mlp.dense_4h_to_h | 12/12 | 0 | 1 | 0 | 0 | 4 | 0 | 79/90 FAIL | [0.794, 0.930] | 6 / 5 |

**(a) fails for every trained matrix.** Bulk KS ranges from 0.0358 to 0.1883 across the 144 matrix-checkpoints, against thresholds of 0.00885 (768 × 768) and 0.01025 (768 × 3072). The step-0 full-spectrum KS ranges from 0.0025 to 0.0069.

**Step-0 gate.** 71 of 72 matrices pass. The failure is attention.dense in layer 7: KS 0.0048 (below 0.02), but 1 value above TW99. At the nominal 1% rate per matrix, 72 matrices give an expected 0.72 matrices with an outlier, and P(at least 1) = 1 − 0.99⁷² = 0.515. One failure is consistent with chance, so the instrument check is taken as passed. It does not affect the outcome below.

### A2.2 Consequence under A1.5

The A1.5 rule triggered for Pythia-160M: 0 of 72 matrices pass (a)+(b) at both checkpoints, and 0 of 72 pass at either. Confirmatory claims for H1, H2 and H3 are withdrawn for this model, and the regime-gate failure is reported as a primary finding. The (c) results stand as reported, but they cannot change this outcome, because a matrix must pass all three criteria.

### A2.3 Exploratory analyses, declared before running

Everything in this section is exploratory and descriptive. None of it is confirmatory, and none of it reinstates a confirmatory claim for any model.

**(i) Regime gate on Pythia-70M and Pythia-410M.**
- *Checkpoints.* Gates (a) and (b) are evaluated on every matrix at step72000 and step143000, with `stage1_gate_and_regime.py --model 70m` and `--model 410m`. The step-0 gate runs at step0 as part of the same script.
- *Thresholds.* The 160M thresholds cover only 160M's shapes. The new shapes are 512 × 512 and 512 × 2048 for 70M, and 1024 × 1024 and 1024 × 4096 for 410M. Their thresholds are derived first, before any 70M or 410M gate is evaluated, with `scripts/derive_regime_thresholds.py --shapes 512x512 512x2048 1024x1024 1024x4096` (output `results/synthetic/regime_thresholds_70m_410m.json`). The procedure is the one in A1.5: 1000 matrices per shape, Gaussian noise plus the same 6 spikes, the 99th percentile, seed 0, and one generator per shape (seed + its position in that list). The gate code takes each matrix's thresholds by shape from the `regime_thresholds*.json` files, and it refuses to run if a shape is missing or two files disagree.
- *Skipping (c).* (c) is skipped for a matrix type when no matrix of that type passes (a)+(b) at both checkpoints (`--skip-c-if-ab-fail`). A matrix must pass all three criteria, so (c) cannot change the outcome. The skip is recorded in the output and reported. For a type where some matrix passes, (c) runs as it did for 160M.
- *Outputs.* `results/stage1/summary_70m.json` and `summary_410m.json`.

**(ii) Regime trajectory.** For every matrix of Pythia-70M, 160M and 410M, at steps 0, 1000, 8000, 36000, 72000 and 143000, the script computes:
- bulk KS (gate a);
- bulk-vector IPR (gate b);
- the TW99 outlier count r;
- the excess kurtosis of the entries.

Each checkpoint is analysed on its own, and nothing is compared across checkpoints. Pass flags for (a) and (b) are descriptive here. Script `scripts/regime_trajectory.py --model <size>`; outputs `results/stage1/summary_trajectory_<size>.json`.

**(iii) No persistence-vs-importance tests are planned.** Any persistence statistic shown later is descriptive only. It carries the explicit caveat that the null is uncalibrated in this regime.

---

## Amendment 3 — October 27, 2026

Everything above this line, including Amendments 1 and 2, is unchanged. This amendment records the descriptive Stage 1 observations for Pythia-70M and Pythia-410M, which were run under A2.3 (i) and (ii). It also declares one exploratory robustness analysis of gate (a), before it is run.

**What had been read when this was written.**
- Everything listed in Amendment 2.
- Pythia-70M and Pythia-410M at all six checkpoints of §4, all layers: the step-0 gate and gates (a) and (b) (`stage1_gate_and_regime.py --model 70m --skip-c-if-ab-fail` and `--model 410m --skip-c-if-ab-fail`), and the regime trajectory (`regime_trajectory.py --model <size>`).
- Pythia-160M at all six checkpoints, all layers: the regime trajectory.
No cross-checkpoint overlap, persistence statistic, stability residual, perplexity or ablation has been computed on real weights.

### A3.1 Stage 1 observations (Pythia-70M and Pythia-410M)

These are descriptive, under A2.3. They come from the committed summaries `results/stage1/summary_70m.json` and `summary_410m.json` (pass counts, step-0 gate) and `results/stage1/summary_trajectory_70m.json`, `summary_trajectory_160m.json` and `summary_trajectory_410m.json` (trajectory). Thresholds are those of `results/synthetic/regime_thresholds_70m_410m.json`: (a) 0.01277 (512 × 512), 0.01412 (512 × 2048), 0.00714 (1024 × 1024), 0.00783 (1024 × 4096).

**Pass counts.** Entries are pass counts out of 6 layers (70M) or 24 layers (410M), as (a) / (b) / (a)+(b).

| Type | 70M step-0 gate | 70M 72k | 70M 143k | 410M step-0 gate | 410M 72k | 410M 143k |
|---|---|---|---|---|---|---|
| Q | 6/6 | 0 / 1 / 0 | 0 / 2 / 0 | 24/24 | 0 / 8 / 0 | 0 / 2 / 0 |
| K | 6/6 | 0 / 1 / 0 | 0 / 0 / 0 | 24/24 | 0 / 3 / 0 | 0 / 2 / 0 |
| V | 5/6 | 0 / 3 / 0 | 0 / 3 / 0 | 23/24 | 0 / 17 / 0 | 0 / 10 / 0 |
| attention.dense | 5/6 | 0 / 3 / 0 | 0 / 4 / 0 | 23/24 | 0 / 11 / 0 | 0 / 11 / 0 |
| mlp.dense_h_to_4h | 6/6 | 0 / 4 / 0 | 0 / 3 / 0 | 24/24 | 0 / 20 / 0 | 0 / 15 / 0 |
| mlp.dense_4h_to_h | 6/6 | 0 / 5 / 0 | 0 / 3 / 0 | 24/24 | 0 / 11 / 0 | 0 / 11 / 0 |

- **(a) fails for every trained matrix of both models.** Bulk KS ranges from 0.0312 to 0.2397 across the 72 matrix-checkpoints of 70M, and from 0.0105 to 0.2248 across the 288 of 410M.
- **(a)+(b).** 0 of 36 (70M) and 0 of 144 (410M) matrices pass at either checkpoint. The A1.5 rule is met for both models, as it was for 160M (A2.2).
- **(c)** was skipped for every type of both models under `--skip-c-if-ab-fail` (A2.3 (i)); the skip is recorded in each summary's `regime_c`.

**Step-0 gate.** The step-0 full-spectrum KS ranges from 0.0042 to 0.0093 (70M) and from 0.0020 to 0.0047 (410M), all below 0.02. Each failure has exactly 1 value above TW99.
- 70M: 2 of 36 fail (V layer 3, attention.dense layer 5). At the nominal 1% per matrix, the expected count is 0.36, and P(at least 2) = 0.050.
- 410M: 2 of 144 fail (V layer 5, attention.dense layer 14). The expected count is 1.44, and P(at least 2) = 0.423.
The 70M count is at the edge of what chance explains. It is reported, not explained, and it does not affect the outcome above.

**Trajectory: first checkpoint at which most layers fail (a).** Counts are matrices failing (a), i.e. bulk KS above the shape's threshold, from the `per_layer` bulk KS in the trajectory summaries. No matrix of any model fails (a) at step0.

| Model | step1000, all types | First checkpoint where more than half the layers fail, per type |
|---|---|---|
| 70M | 27/36 | step1000 for Q, K, attention.dense and both MLP types; step8000 for V (2/6 at step1000) |
| 160M | 52/72 | step1000 for Q, K, attention.dense and mlp.dense_4h_to_h; step8000 for V (3/12) and mlp.dense_h_to_4h (6/12) |
| 410M | 81/144 | step1000 for Q, K, attention.dense and mlp.dense_4h_to_h; step8000 for V (0/24) and mlp.dense_h_to_4h (0/24) |

From step8000 on, every matrix of every model fails (a).

### A3.2 Exploratory robustness analysis: best-case MP fit, declared before running

This is exploratory. It does not change gate (a), and it reinstates no confirmatory claim for any model, whatever its result.

**Question.** σ̂ comes from the median singular value (§2). When the TW99 outlier count r is large, signal inflates the median, so σ̂ is biased up and the normalised bulk is compressed. Could that bias alone be why gate (a) fails?

**Statistic.** For every trained matrix at step72000 and step143000 in Pythia-70M, 160M and 410M:
- For a trial σ, the bulk is the squared normalised singular values s²/(σ²n) at or below that σ's TW99 edge, and its KS distance to MP(β) is computed as in `bulk_ks` (`rmt.mp.ks_vs_mp`).
- The best-case KS is the minimum of this KS over σ, a 1D search. The grid is 401 log-spaced values of σ/σ̂ over [0.25, 2.0], plus σ/σ̂ = 1 exactly. The search is then refined with 201 evenly spaced values between the two grid neighbours of the minimum. Because σ̂ itself is in the grid, the best-case KS is never above `bulk_ks`.
- A matrix passes best-case (a) if its best-case KS is at or below its shape's (a) threshold (the same thresholds as A1.5 and A2.3).
- Also recorded per matrix: the optimal σ/σ̂, the bulk size at the optimum, and the TW99 outlier count r at the optimum.

**Report.** Best-case (a) pass counts per model, matrix type and checkpoint.

**Interpretation, fixed now.**
- If no matrix passes, gate (a)'s failures do not come from bias in σ̂: no single noise level makes the bulk MP-like.
- If some matrices pass, this does not show that they are in the spiked-model regime. The thresholds were calibrated for the median-σ̂ statistic, and minimising over σ lowers KS under pure noise too, so the best-case test is lenient. The passing matrices are reported with their optimal σ/σ̂ and bulk size.

**Script and output.** `scripts/robustness_best_mp_fit.py`; output `results/stage1/summary_best_mp_fit.json`. Weights come from the local cache.

---

## Amendment 4 — October 27, 2026

Everything above this line, including Amendments 1 to 3, is unchanged. This amendment records the outcome of the A3.2 robustness analysis and pre-registers a new confirmatory hypothesis, H5, before any code for it exists. It also declares three exploratory analyses before they are run. Nothing in this amendment may be changed after any H5 perplexity is computed.

**What had been read when this was written.**
- Everything listed in Amendment 3.
- The A3.2 best-case MP fit for Pythia-70M, 160M and 410M at step72000 and step143000 (`robustness_best_mp_fit.py`, output `results/stage1/summary_best_mp_fit.json`).
- The TW99 outlier counts r of every matrix at all six checkpoints, from the trajectory summaries. These counts set the size of the bulk that H5 randomizes.
- Hugging Face metadata only, for A4.6 (ii) and (iii): repository lists, branch names, file sizes, and the OLMo-1B-0724 `config.json` and model card. No PolyPythia or OLMo weights.

No forward pass with checkpoint weights has been run, and the frozen eval set (`configs/eval.json`) has not been tokenised. The only forward passes were runtime benchmarks on randomly initialised Pythia-70M and 160M architectures with random token ids. No perplexity, ablation, cross-checkpoint overlap, persistence statistic or stability residual has been computed on real weights.

### A4.1 A3.2 outcome

0 of 504 trained matrix-checkpoints pass gate (a) under the best-case σ: 72 for 70M, 144 for 160M and 288 for 410M, at step72000 and step143000. The smallest best-case KS is 1.09 times its shape's threshold (410M); the smallest for 70M is 1.83 and for 160M 2.28. Source: `results/stage1/summary_best_mp_fit.json`. Under the interpretation fixed in A3.2, gate (a)'s failures do not come from bias in σ̂: no single noise level makes the bulk MP-like.

### A4.2 Why H5, and why the primary comparison uses subspace-matched noise

The regime gate failed for every trained matrix of all three models (A2.2, A3.1, A4.1), so H1 to H3 have no confirmatory claims. H5 does not use the spiked-model null, ρ̂ or any cross-checkpoint statistic. It asks a functional question directly: does the trained model depend on the specific orientation of its bulk singular vectors, beyond the singular values? Staats et al. (arXiv:2410.17770) showed that *removing* small singular values raises perplexity. H5 keeps every singular value and destroys only the bulk directions, so a positive result cannot come from lost spectral mass.

**The baseline.** Bulk randomization is compared against a random disturbance of equal Frobenius norm. Comparing it against the unmodified model would be close to guaranteed to succeed, because the bulk is most of the spectrum (see below). The disturbance is chosen so that, under the noise hypothesis, it should be at least as damaging as the bulk randomization. The noise hypothesis says the bulk directions carry no function beyond the spectrum.

**Why not isotropic noise.** Isotropic Gaussian noise E spreads its energy over all input directions. The change made by bulk randomization, W′ − W, lies entirely in the complement of the top-r input directions. Suppose a layer's input activations concentrate in that complement. Then the bulk randomization changes the layer's outputs more than isotropic noise of equal norm does: the output energy is larger by up to about d_in/(d_in − r), where d_in is the matrix's input dimension. The orientation of the bulk need not carry any function for this to happen.

This concentration is plausible. Staats et al. report considerable overlap between the eigenvectors of the activation covariance and the singular vectors of the smallest singular values, mainly in non-square matrices, though not in the MLP down-projection. Under isotropic noise, D > 0 could therefore arise under the noise hypothesis from activation geometry alone.

**Subspace-matched noise.** The primary comparison restricts the noise to the bulk subspace, E = P_U⊥ G P_V⊥ (A4.3). Both disturbances then act only on the complements of the top-r left and right singular subspaces. Activation geometry affects them equally, and the top-r singular pairs are untouched by either. One difference remains:
- Bulk randomization preserves every singular value.
- Subspace noise inflates the bulk spectrum. The bulk block becomes W_bulk + E, with ‖W_bulk + E‖²_F ≈ ‖W_bulk‖²_F + ‖E‖²_F.

So under the noise hypothesis, D ≤ 0 is expected, and D > 0 requires the bulk's specific orientation to carry function. This expectation is not a guarantee. Equal Frobenius norm is not equal functional size, and the network is nonlinear.

**Isotropic noise as a secondary comparison.** Isotropic matched noise is kept as a secondary comparison, with no significance claims. It is conservative with respect to the top directions. It moves them, and the bulk randomization does not. The share of its energy that falls on the top-r singular subspaces (rows or columns) is r(m + n − r)/(mn). For example, this is 0.33 for a 160M Q matrix at its median r = 140, and 0.15 for a 160M mlp.dense_h_to_4h matrix at its median r = 93.5. But it is confounded by activation geometry, as above.

The regime gate does not apply to H5. H5 is tested on every matrix, whether it passed the gate or not.

**Top-r is an operational definition.** r is the TW99 outlier count, computed with median σ̂ exactly as in the gate code (§2, A1.5). In this regime, TW99 is not a valid split between signal and noise: it counts noise as signal under heavy tails (A1.1), and gate (a) fails even at the best-case σ (A4.1). H5 therefore claims nothing about the kept directions being "the signal". They are the r largest singular directions. At step143000 the median r ranges from 45 to 146 across matrix types and models (minimum 2, maximum 206; trajectory summaries), so the bulk is most of the spectrum.

### A4.3 Interventions

Each matrix W (m × n, oriented so that m ≤ n as in the gate code) has SVD W = U S Vᵀ, with singular values in descending order. Fused QKV is split into Q, K and V first (§4). Only the block being treated is modified, and it is written back into the fused weight. Biases, LayerNorms, embeddings and the unembedding are left unchanged. Models run in float32. All conditions of one model run on the same device (Apple MPS locally), and the device is logged.

**(i) Bulk randomization.**
- *Bulk.* The bulk is indices r+1, …, m, with r computed on that matrix at its own checkpoint.
- *Dose.* d ∈ {10%, 25%, 50%, 100%}. A subset B of k = round(d · (m − r)) bulk indices is drawn uniformly without replacement. At 100%, B is the whole bulk.
- *Replacement.* The kept columns are the top r and the bulk indices outside B. The columns U_B are replaced by a Haar-random orthonormal basis of the orthogonal complement of the kept columns of U. The columns V_B are replaced, independently, by k Haar-random orthonormal vectors in the orthogonal complement of the kept columns of V. Bases are drawn by QR of a Gaussian matrix, with signs fixed so that R has a positive diagonal.
- *Result.* The modified matrix is W′ = U′ S V′ᵀ. Its singular values equal those of W, its top-r singular pairs equal those of W, and so do its untreated bulk pairs.

**(ii) Subspace-matched noise (primary baseline).**
- *Construction.* W″ = W + E, with E = P_U⊥ G P_V⊥. G is an m × n matrix with iid Gaussian entries. P_U⊥ = I − U_r U_rᵀ and P_V⊥ = I − V_r V_rᵀ project onto the orthogonal complements of the top-r left and right singular subspaces of W.
- *Scaling.* E is rescaled so that ‖E‖_F = ‖W′ − W‖_F exactly. W′ here is from the same draw of (i), on the same matrix, at the same dose.

**(iii) Isotropic matched noise (secondary baseline).** As (ii), but with E = G, unprojected, and the same rescaling.

**Draws.** There are 3 draws per (model, checkpoint, scope, dose). Draw j has its own seed, which sets the subset B, the Haar bases and both noise matrices. Seeds are logged. For each intervention, per-window NLL is averaged over the 3 draws before testing, and the spread between draws is reported.

**Scopes.**
- *Unit (primary).* One matrix type in one layer. There are 6 types (Q, K, V, attention.dense, mlp.dense_h_to_4h, mlp.dense_4h_to_h). That gives 36 units for 70M, 72 for 160M and 144 for 410M.
- *Per type (secondary).* One matrix type in all layers at once, with the matched norm set matrix by matrix.

### A4.4 Outcome and test statistic

- **Evaluation.** The frozen eval set in `configs/eval.json`: wikitext-103 test, 200 non-overlapping windows of 512 tokens, the Pythia tokenizer as pinned there.
- **Per-window effect.** NLL(w) is the mean token NLL of window w. For intervention X ∈ {bulk, subspace noise, isotropic noise}, Δ_X(w) = NLL_X(w) − NLL_unmodified(w), with NLL_X averaged over the 3 draws.
- **Primary statistic.** D(w) = Δ_bulk(w) − Δ_subspace(w).
- **Secondary statistic.** D_iso(w) = Δ_bulk(w) − Δ_isotropic(w).
- **Paired bootstrap.** 10,000 resamples of the 200 windows. Each resample uses the same window indices for all interventions. The one-sided p-value for D > 0 is (1 + #{resamples with mean D ≤ 0}) / 10,001. The seed is logged.
- **Resolution.** The smallest attainable p is 1/10,001 ≈ 1.0 × 10⁻⁴. This does not bind the criterion in A4.5. At k ≥ N/2 rejections, the BH threshold is kq/N ≥ 0.005.
- **Effect sizes (descriptive).** Every unit and every dose gets the relative perplexity increase exp(mean_w Δ_X) − 1 for all three interventions, at both checkpoints, with the spread between draws. All windows have equal length, so this is the change in perplexity over the eval set. No threshold on these effect sizes is part of H5.

### A4.5 Hypothesis H5 (confirmatory)

**Prediction.** At step143000, randomizing the bulk at 100% dose raises NLL more than subspace-matched noise does, per unit: D > 0.

**Criterion.** For each model, the 100%-dose unit tests of D (A4.4) are Benjamini–Hochberg corrected across all of the model's units at q = 0.01. A model meets H5 if D > 0 is significant after correction in at least half of its units: at least 18 of 36 (70M), 36 of 72 (160M) and 72 of 144 (410M).

**Kill criterion.** H5 fails if fewer than 2 of the 3 model sizes meet the criterion.

**Models.** Pythia-70M and 160M locally, and 410M once cluster access is available. If 410M has not been evaluated by November 22, 2026 (the end of Stage 4), H5 is decided on 70M and 160M alone and must meet the criterion in both. 410M results that arrive later are reported as a replication and do not overturn that decision.

**Step-0 sanity check (not part of the kill).**
- *Test.* The same per-unit comparison of D runs on the step-0 weights of each model, with r computed at step0. Nearly every step-0 matrix has r = 0 (max r = 1; trajectory summaries). So at step0 the bulk randomization rotates both singular bases of the whole matrix, and subspace-matched noise is, in effect, isotropic.
- *Rule.* A majority of units must show no significant D > 0, under the same one-sided test and BH correction at q = 0.01. If they do not, the pipeline is debugged and the check rerun before any trained result is interpreted. Every run of the check is reported.
- *Why one-sided.* At step0 the matched noise has about √2 times the norm of W, so W + E has about three times the entry variance of the init. Noise can therefore be systematically, and correctly, more harmful than a rotation (D < 0). A two-sided check would flag that as a pipeline fault when it is not one.

**Secondary (reported, not part of the kill, no significance claims).**
- *Isotropic comparison.* Per unit, D_iso at 100% dose, at step143000 and step0, with its bootstrap interval.
- *Dose-response.* The all-layers per-type scope: bulk randomization, subspace-matched noise and isotropic noise, all at matched norms, at doses 10%, 25%, 50% and 100%, at step143000 and step0. Reported are the effect sizes of A4.4, and D and D_iso with their bootstrap intervals.

### A4.6 Exploratory analyses, declared before running

These are descriptive. They reinstate no confirmatory claim for H1 to H3, and they do not bear on H5.

**(i) The real-data trap.** This is the naive comparison that §2 and §8 (entry 4) warn against, run on real weights to show the trap, not to test stability.
- *Statistic.* For every matrix of Pythia-70M, 160M and 410M, the bottom 40 singular directions are compared between step72000 and step143000 using the windowed overlap at w = 2, as in `validate_rho.py` (`rmt.overlap.windowed_overlap`). The result is compared against the iid floor (2w + 1)/m. Reported: observed/floor ratio per matrix, summarised per model and type.
- *Also recorded.* The union-subspace ρ̂ (§2) between the two checkpoints. Without it, the trap cannot be shown, because the point is that correlated noise alone inflates the ratio.
- *Not run.* No ρ-null comparison, because the null is uncalibrated in this regime (A2.3 (iii)). Any ratio above 1 is not evidence of learned stable structure.

**(ii) PolyPythia regime check.**
- *Question.* Does the gate (a) failure of A2.2 and A3.1 replicate across training seeds?
- *Models.* `EleutherAI/pythia-{70m,160m,410m}-seed{1,…,9}`, all 9 published seeds of each size.
- *Checkpoints.* Hugging Face lists all six §4 checkpoints (step0, 1000, 8000, 36000, 72000, 143000) as branches of each of the 27 repositories (checked October 27, 2026).
- *Excluded.* The `neox-ckpt-*` repositories (raw GPT-NeoX format) and the 160M-only `data-seed` and `weight-seed` variants. Seed 0 is the standard Pythia already analysed.
- *Statistics.* Gates (a) and (b) and the A2.3 (ii) trajectory statistics at all six checkpoints, using the existing thresholds for these shapes.
- *Storage.* The total download is about 78 GB, which is more than the local free space. Each checkpoint is therefore downloaded, analysed and deleted before the next. Only the per-matrix statistics are kept.

**(iii) OLMo regime check.**
- *Question.* Does the gate (a) failure appear outside the Pythia family? This bears on threat §6, "a single model family".
- *Model.* `allenai/OLMo-1B-0724-hf`: 16 layers, hidden size 2048, MLP width 8192, no biases.
- *Checkpoints.* Four are used. The model card describes staged training with a final annealing stage, and `main` is not byte-identical to the last step branch. Including both separates the annealing stage from pre-training.
  - `step0-tokens0B`.
  - `step727000-tokens1524B`, the midpoint of the 1,454,000 published steps, mirroring Pythia's step72000 of 143000.
  - `step1454000-tokens3048B`, the last step branch.
  - `main`, the released final model.
- *Matrices.* q, k, v and o (2048 × 2048), and gate, up and down (2048 × 8192 after orientation).
- *Thresholds.* Thresholds for 2048 × 2048 and 2048 × 8192 are derived first with `derive_regime_thresholds.py`, by the A1.5 procedure, before any OLMo gate is evaluated (as in A2.3 (i)).
- *Storage.* Each checkpoint is about 5.1 GB in float32, and is downloaded, analysed and deleted in turn.

## Amendment 5 — October 29, 2026

Everything above this line, including Amendments 1 to 4, is unchanged. This amendment records the outcome of H5 and declares one diagnostic and one exploratory reanalysis before either is run. Neither can change the outcome recorded in A5.1 and A5.2.

**What had been read when this was written.**
- The H5 outputs of `scripts/run_h5.py` for Pythia-70M and 160M at step0 and step143000, and the `scripts/analyze_h5.py` report for 160M (`results/h5/analysis.json`, written 2026-10-28T12:12).
- The 70M step-0 sanity check (20 of 36). It was reproduced on October 29 from the stored files, with only the count printed. `results/h5/analysis.json` holds 160M only, because a later 160M-only run of `analyze_h5.py` overwrote the file.
- An integrity check of all four run folders (October 28). Two overnight runners overlapped, and 303 160M evals were computed twice. Every expected file is present exactly once, with 200 finite windows. Every draw's seed is the registered one. A recomputed sample of 22 evals is bit-identical to the stored files.

The 70M step143000 result has not been shown. `analyze_h5.py` withheld it because the 70M step-0 check failed. No sanity override has been run (`results/h5/override_log.jsonl` does not exist). 410M has not been run.

### A5.1 H5 outcomes

- **160M step-0 sanity check: passed.** D > 0 is significant after BH (q = 0.01) in 30 of 72 units, a minority.
- **160M H5: criterion not met.** D > 0 is significant after BH in 24 of 72 units at step143000. The criterion needs 36.
- **70M step-0 sanity check: failed.** D > 0 is significant after BH in 20 of 36 units, a majority. Under A4.5, the 70M step143000 result is withheld. It is not reported or interpreted here.

### A5.2 Consequence under A4.5

**H5 fails.** 160M does not meet the criterion. 70M cannot be counted as meeting it unless its step-0 failure traces to a pipeline bug that is found and fixed, and the check is rerun and passes. Without that, at most one of three sizes (410M) could meet the criterion, and the kill rule needs two.

With 410M demoted to a descriptive replication (A5.5), H5 is decided on 70M and 160M alone and must meet the criterion in both. 160M does not, so **H5 fails whatever a 70M debug finds.**

The A5.3 diagnostic cannot rescue either size:
- If it shows the per-unit test is anticonservative, then 70M's test is not valid, and an invalid test cannot meet the criterion.
- An anticonservative test inflates rejections, so the 160M shortfall (24 of 36) stands.

### A5.3 Diagnostic, declared before running: an A/A test of the per-unit procedure

**Hypothesis.** The A4.4 bootstrap resamples windows and treats the 3 draws as fixed. It therefore ignores draw-to-draw variance and is anticonservative. Two draws of the *same* intervention differ only in their seed. Conditional on those seeds, their mean NLL difference over windows is not zero. A window bootstrap tests that conditional difference, and with 200 windows it can find it significant. A high A/A significance rate would confirm the hypothesis, and would explain the 70M step-0 failure without a pipeline bug.

**Procedure.** Only the existing unit files at 100% dose are used. No new eval is run.
- *Scope.* Each model (70M, 160M), checkpoint (step0, step143000), intervention (bulk, subspace, isotropic), and ordered pair of draws (j, k) with j ≠ k: 6 ordered pairs.
- *Statistic.* A(w) = NLL_{X,j}(w) − NLL_{X,k}(w).
- *Test.* The one-sided paired bootstrap of A4.4 for mean A > 0: 10,000 resamples, the same index matrix (seed 0), p = (1 + #{mean A ≤ 0}) / 10,001.
- *Correction.* BH at q = 0.01 across the model's units, within each family (model, checkpoint, intervention, ordered pair). This is the same correction as A4.5.
- *Reported.* Per family and pooled per model and checkpoint:
  - the fraction of units significant after BH;
  - the unadjusted fraction with p ≤ 0.01;
  - the median p.

**Expected under a valid procedure.** The draws are exchangeable, so every unit is null. BH then bounds the chance of any rejection in a family at q, so the BH-significant fraction should be near 0. The unadjusted fraction with p ≤ 0.01 should be near 0.01.

**Rule.** The per-unit procedure is called anticonservative for a model and checkpoint if the pooled unadjusted fraction with p ≤ 0.01 exceeds 0.05, five times nominal.

**Limits.**
- A difference of single draws carries twice the per-draw variance. A4.4's D compares two 3-draw means and carries 2/3 of it, if draws are independent with equal variance. So the A/A rate overstates the primary test's excess false-positive rate. It shows the direction and rough size of the problem, not a calibration.
- Including 70M step143000 is acceptable because A/A compares draws within one intervention and contains no bulk-versus-noise contrast. It reveals nothing about H5.

### A5.4 Exploratory draw-level reanalysis, declared before running

This is descriptive only. It cannot overturn A5.1 or A5.2, and it makes no significance claims.

**Statistic.** The 3 draws are treated as replicates.
- For unit u and draw j: d_{u,j} = mean_w (NLL_{bulk,j}(w) − NLL_{subspace,j}(w)). The baseline cancels.
- The same with isotropic noise in place of subspace noise, as a secondary.
- Per unit: the mean over draws, d̄_u (equal to the A4.4 mean D); the between-draw standard deviation s_u; t_u = d̄_u / (s_u / √3), with 2 degrees of freedom; and whether all three d_{u,j} > 0.

**Reference.** For each model, the step-0 values of the same statistics. Reported for each model and checkpoint:
- the median and range of t_u;
- the fraction of units with all three d_{u,j} > 0;
- the fraction of step143000 units with t_u above the 95th percentile of that model's step-0 t_u;
- per type, the median d̄_u and the per-draw relative perplexity increases exp(mean_w Δ_{X,j}) − 1.

Step0 is a reference for the same statistic, not a null. Matched noise at step0 is expected to be the more harmful (D < 0, A4.5), which shifts the reference downwards.

**Scope.** 70M step0, 160M step0 and 160M step143000. 70M step143000 is excluded while the 70M step-0 check stands failed, as A4.5 requires.

### A5.5 410M

410M is deferred until the A5.3 diagnostic is done. It will then be run only as a descriptive replication, or not at all. Under either choice it is not part of the kill rule. That decision, and the reason for it, will be recorded in a later amendment before any 410M evaluation.

## Amendment 6 — October 30, 2026

Everything above this line, including Amendments 1 to 5, is unchanged. This amendment records two problems with checkpoints used in A4.6 (ii) and (iii), found after their results were read, and fixes how the affected results are reported. It changes no analysis, no statistic and no threshold, and it does not bear on H1 to H3 or H5.

**What had been read when this was written.**
- The A4.6 outputs: `results/exploratory/trap_real_data.json`, `summary_polypythia.json`, `summary_olmo.json`, and the per-matrix records `polypythia_full.json` and `olmo_full.json`.
- Hugging Face discussion #2 on `EleutherAI/pythia-410m-seed3` and `EleutherAI/pythia-410m-seed4`, opened October 25, 2026 by a third party: "pythia-410m-seed3 / seed4: weights are reset to their own step0 initialization mid-training (step75000→76000 and step122000→123000)". Its code was not run.
- The output of `scripts/integrity_polypythia.py` (`results/exploratory/integrity_polypythia.json`), and Hugging Face metadata for `allenai/OLMo-1B-0724-hf`.

### A6.1 PolyPythia 410M seeds 3 and 4 restart from their own step-0 weights

The claim comes from discussion #2. It was checked independently with `scripts/integrity_polypythia.py`. For seed 3 the script streamed step0, step72000, step75000, step76000 and step143000; for seed 4 it streamed step0, step72000, step122000, step123000 and step143000. It compared Q, K, V, attention.dense, mlp.dense_h_to_4h and mlp.dense_4h_to_h at layers 0, 12 and 23, and embed_in.

**The files are intact.** For all ten checkpoints, the SHA-256 of `pytorch_model.bin` equals the LFS sha256 Hugging Face lists. Every commit used in A4.6 (ii) equals the one recorded in `polypythia_full.json`. Each repository has 155 branches with one identical `config.json`. The seed-3 and seed-4 step-0 weights are distinct (cosine ≤ 0.002 on the compared matrices).

**The weights restart.** Medians over the 13 matrices other than the output projections (range in brackets):

| run | cosine(after, own step0) | cosine(after, before) | cosine(before, own step0) |
|---|---|---|---|
| seed 3, step75000 → step76000 | 0.975 [0.93, 0.99] | 0.19 [0.06, 0.55] | 0.19 [0.05, 0.55] |
| seed 4, step122000 → step123000 | 0.996 [0.98, 1.00] | 0.16 [0.05, 0.53] | 0.16 [0.04, 0.52] |

The output projections (attention.dense, mlp.dense_4h_to_h) show the same pattern. Their norms fall back to near their step-0 values at the restart (layer-12 attention.dense: seed 3 from 27.4 to 4.1, seed 4 from 24.1 to 2.7; 2.7 at step0). The checkpoint after each restart is close to the run's own step0, and no closer to the checkpoint before it than step0 is.

This is recorded as follows: seed 3 restarted from its own step-0 weights between step75000 and step76000, and seed 4 between step122000 and step123000. Two things the check cannot tell apart:
- whether the restart was from step0 itself or from a very early checkpoint;
- whether training data order and learning rate continued from the pre-restart step.

The checkpoints after each restart, up to step143000, continue from the restarted weights. Seed 4 step143000 has cosine 0.93 [0.83, 0.98] with its own step0, against 0.18 [0.08, 0.56] with its step72000. Seed 3 step143000 has 0.54 [0.36, 0.88] with its own step0.

**Affected A4.6 (ii) checkpoints.** Among the six A4.6 checkpoints, only step143000 of 410M seed 3 and of 410M seed 4 come after a restart. Their step0, 1000, 8000, 36000 and 72000 checkpoints come before it. No other size or seed was checked for a restart. The discussion's claim that no other run shows one was not verified.

### A6.2 Reporting rule for A4.6 (ii)

- **Two versions.** Every PolyPythia summary is reported twice:
  1. with all checkpoints, as in `summary_polypythia.json`;
  2. with the post-restart checkpoints excluded: 410M seed 3 step143000 and 410M seed 4 step143000.
- **How version 2 is computed.** It comes from the existing per-matrix records, with no new download and no change to any statistic or threshold. A checkpoint of another size or seed is added to the exclusion only if `integrity_polypythia.py` verifies a restart in it, and only through a later amendment.
- **Post-restart checkpoints.** They are discussed separately, as descriptive observations only. They are not counted for or against replication of the gate failure across seeds. For example, 34 of 144 matrices pass gate (a) at 410M seed 4 step143000. This is a property of a checkpoint about 20,000 steps after a restart, not of a seed.

### A6.3 OLMo `main` and step1454000 do not separate annealing from pre-training

A4.6 (iii) included both `main` and `step1454000-tokens3048B`, because `main` is not byte-identical to the last step branch and could separate the final annealing stage from pre-training.
- **The files differ.** The two have different commits (`d7cbab7…`, committed 2024-08-05; `5154fab…`, committed 2024-06-21), and both safetensors shards have different LFS hashes at equal sizes.
- **The statistics do not.** Across all 112 matrices, bulk KS is identical, bulk IPR and excess kurtosis agree to within 4 × 10⁻⁷ relative, and r and both gate flags are identical.
- **What follows.** At the precision of the regime statistics, the two checkpoints are the same weights. The pair does not separate annealing from pre-training, and A4.6 (iii) makes no statement about annealing. `main` and step1454000 are reported as one result.
- **Not checked.** The weights were not compared directly, and which training stage `main` corresponds to was not established.

**A6.4 Note, October 30, 2026.** The A6.1 sentence "cosine ≤ 0.002 on the compared matrices" for the seed-3 and seed-4 step-0 weights was based on 3 of the 19 compared matrices. Over all 19, the cosine ranges from −0.0007 to 0.0013 (`integrity_polypythia.json`, `cross_seed_step0_cosine`).

## Amendment 7 — October 30, 2026

Everything above this line, including Amendments 1 to 6, is unchanged. This amendment records three checks made after the A4.6 results were read: the OLMo step-0 weights, 410M seed 6, and the H5 record files. It changes no analysis, statistic, threshold or outcome, and it does not bear on H1 to H3 or H5.

**What had been read when this was written.**
- Everything listed in Amendment 6, and `results/exploratory/summary_olmo.json`, in which several step0-tokens0B matrices have bit-identical bulk KS, bulk IPR and excess kurtosis.
- The outputs of `scripts/olmo_tensor_hashes.py` (`results/exploratory/olmo_tensor_hashes.json`) and of `scripts/integrity_polypythia.py --seeds 6` (`results/exploratory/integrity_polypythia.json`, key `410m/seed6`).

### A7.1 OLMo step-0 weights repeat; the loader does not

`olmo_tensor_hashes.py` read every tensor of all four A4.6 (iii) revisions over HTTP range requests, at the recorded commits, and ran the loader of `olmo_regime.py` unchanged on them.
- **Loader.** At every revision, every (type, layer) requests its own tensor, `model.layers.<i>.<proj>.weight`; no name is requested twice; and every yielded matrix equals an independent float64 conversion of the tensor served for that name. It is not a loader bug, and `olmo_regime.py` is not rerun.
- **Step 0, exact copies in the checkpoint.** The raw bytes of q, k and v in layer 0 equal those of layer 14.
- **Step 0, scaled copies.** On a fixed sketch of 200,000 entry positions, 12 more pairs of matrices are scaled copies (correlation 1.000000, largest residual ≤ 1.4 × 10⁻⁷ of the maximum entry, float32 rounding): o in layers 0 and 14 copy q in layer 11; o in layers 1 and 15 copy q in layer 15; o3 ← q3, o4 ← q1, o7 ← q4, o9 ← q6, o12 ← q9, o13 ← q10. Every fitted scale equals 1/√(2(L+1)) for the o layer L. Two of them (o7 = q4/4, o1 = q15/2) are exact in floating point, which is why their statistics coincided to the last bit.
- **Count.** At step0 the 112 matrices are 99 distinct matrices up to scale. The A4.6 (iii) step-0 pass counts (112/112 for (a), 111/112 for (a)+(b)) are therefore not counts over independent matrices.
- **Step 0, partial copies.** Four more pairs share a fraction of their entries exactly, with the same scale pattern: up1 and up15 (97% of sketch positions), down0 and down14 (76%), o2 and q13 (65%), down1 and down15 (34%). Two pairs are correlated with no shared entries: o5 and q2 (0.32), up0 and up14 (0.20).
- **Bulk-KS ties.** `rmt.mp.ks_vs_mp` evaluates the CDF difference on a fixed 400-point grid, so bulk KS can tie exactly between matrices of one shape. Of the bulk-KS ties at step0, all but one are the copies above; the exception is k in layer 4, which ties with o12 and q9 without being a copy.
- **Trained checkpoints.** At step727000, step1454000 and `main` no two tensors are identical in raw bytes, and no pair of projection weights is a scaled copy. The correlations above sketch noise (0.51 or less) are all between matrices of one layer (o and vᵀ, downᵀ and up or gate, q and k), and at most 0.01% of sketch positions agree between any such pair. The trained A4.6 (iii) results are unaffected.
- **Not established.** How the OLMo initialisation produced these copies. They are consistent with random-number streams reused across tensors, but this was not checked against the training code.

### A7.2 410M seed 6 shows no restart between step0, step72000 and step143000

Gate (a) passes for one trained Pythia matrix from step8000 on (A6.2 version 2): attention.dense of 410M seed 6 at step72000. `integrity_polypythia.py` checked seed 6 at step0, step72000 and step143000, at layers 0, 12, 18 and 23, with the same procedure as A6.1.
- Each file's SHA-256 equals the LFS sha256, and each commit equals the one recorded in `polypythia_full.json`.
- The median cosine with the run's own step0, over the 17 matrices other than the output projections (embed_in included), is 0.190 at step72000 and 0.168 at step143000. Seeds 3 and 4 gave 0.16 to 0.19 before their restarts and 0.975 to 0.996 after one (A6.1). Step143000 against step72000 is 0.956.
- Layer-18 attention.dense has cosine 0.029 with its step0 and norm 31.8, against 2.7 at step0.
- **Recorded as:** no restart between step0 and step143000 that this window can see. A restart before step72000 followed by long training is not excluded. The pass is a property of a trained matrix. Under A6.2, seed 6 is not added to the exclusion.
- Seed 6's branch `step88000` has no `config.json`; the other 154 branches share one config.

### A7.3 H5 record files

`results/h5/analysis.json` (A5 preamble) is replaced by tracked per-model records, `results/h5/analysis_70m.json` and `analysis_160m.json`, written by `scripts/analyze_h5.py`. That script now always analyses 70M and 160M together. The statistics, tests and thresholds of A4.4 and A4.5 are unchanged, and the 160M unit statistics equal those of the earlier file. Each record has:
- a `verdict` field that applies A5.2 and A5.5: decided on 70M and 160M, both must meet the criterion, and a model whose step-0 check failed cannot count as meeting it;
- the A4.5 rule alone, as `verdict_a4_5`.

Recorded values: 70M step-0 check 20 of 36, failed, step143000 withheld; 160M step-0 check 30 of 72, passed; 160M step143000 24 of 72, not met. `verdict`: fails. `verdict_a4_5`: pending, because 70M is withheld.

## Amendment 8 — November 2, 2026

Everything above this line, including Amendments 1 to 7, is unchanged. This amendment records that a registered secondary H5 analysis was not run. It is written after the H5 outcome (Amendment 5). It changes no analysis, statistic, threshold or outcome, and it does not bear on H1 to H3 or on the H5 decision.

**What had been read when this was written.**
- Everything listed in Amendment 7.
- The contents of `results/h5/` (which unit and type files exist for each model and checkpoint), `scripts/run_overnight.sh` and the H5 run logs in `results/overnight/`.

### A8.1 The H5 dose-response was run only for 70M at step143000

A4.5 registered a secondary dose-response, reported without significance claims: the all-layers per-type scope (one matrix type in all layers at once), with bulk randomization, subspace-matched noise and isotropic noise at matched norms, at doses 10%, 25%, 50% and 100%, at step143000 and step0.
- **Run.** 70M at step143000 only: all 216 files (6 types × 4 doses × 3 interventions × 3 draws) in `results/h5/70m/step143000/type/`. Under A4.5 this result is withheld, because the 70M step-0 check failed (A5.1). It is not reported or interpreted.
- **Not run.** 160M at step0 and at step143000, and 70M at step0.
- **Why.** The overnight runner (`scripts/run_overnight.sh`, H5 steps added in commit `df39259`, run 2026-10-27) passed `--secondary` to `run_h5.py` only for the 70M step143000 run. The 160M runs, and the 70M step-0 run, computed the primary per-unit analysis only. The dose-response for them was deferred to a later run. After the H5 outcome (Amendment 5), it was not run.
- **Recorded as:** no dose-response result is reported for any model or checkpoint. The H5 decision (A5.2) rests on the primary 100%-dose unit tests alone and is unaffected.

## Amendment 9 — November 3, 2026

Everything above this line, including Amendments 1 to 8, is unchanged. This amendment pre-registers an extension to larger Pythia models and early OLMo checkpoints, before any of their weights is read. It adds two confirmatory hypotheses (H6, H7), an instrument check, a format check, and exploratory analyses. Nothing in it may be changed after any regime statistic is computed on a Pythia-1B, 1.4B, 2.8B, 6.9B or 12B matrix, or on an OLMo-1B checkpoint other than the four A4.6 (iii) revisions. The format check (A9.4) is the only exception, and it runs on a checkpoint that no hypothesis uses.

**What had been read when this was written.**
- Everything listed in Amendment 8.
- Hugging Face metadata only, recorded in `results/extension/hf_meta.json` (retrieved November 3, 2026; committed with this amendment):
  - the branch lists of `EleutherAI/pythia-{1b,1.4b,2.8b,6.9b,12b}` and `allenai/OLMo-1B-0724-hf`;
  - the commit SHA, weight-file names and file sizes at every branch used below;
  - `config.json` of each Pythia model at step143000;
  - the safetensors headers (tensor names, dtypes and shapes) of Pythia-1B, 1.4B and 2.8B, read by HTTP range requests that fetch no tensor data.
- The safetensors headers of the locally cached Pythia-70M, 160M and 410M files used in Stage 1 (all F32).

No weights of Pythia-1B, 1.4B, 2.8B, 6.9B or 12B have been read. No OLMo-1B weights have been read beyond the four A4.6 (iii) revisions. No regime statistic, gate result or threshold has been computed for any new model or shape.

### A9.1 Models, checkpoints and files

| Model | Layers | Hidden | MLP | Oriented shapes | Matrices N | fp16 checkpoint |
|---|---|---|---|---|---|---|
| Pythia-1B | 16 | 2048 | 8192 | 2048 × 2048, 2048 × 8192 | 96 | 2.09 GB |
| Pythia-1.4B | 24 | 2048 | 8192 | 2048 × 2048, 2048 × 8192 | 144 | 2.93 GB |
| Pythia-2.8B | 32 | 2560 | 10240 | 2560 × 2560, 2560 × 10240 | 192 | 5.55–5.68 GB |
| Pythia-6.9B | 32 | 4096 | 16384 | 4096 × 4096, 4096 × 16384 | 192 | 13.85 GB (2 shards) |
| Pythia-12B | 36 | 5120 | 20480 | 5120 × 5120, 5120 × 20480 | 216 | 23.84 GB (3 shards) |

- **Checkpoints.** The six of §4 (step0, 1000, 8000, 36000, 72000, 143000), plus step128, step256 and step512 for the early-onset analysis (A9.7 (ii)). All nine are published as branches of all five repositories. Every download is pinned to the commit SHA recorded in `hf_meta.json`.
- **Matrices.** A matrix is one (type, layer): Q, K and V split per head from query_key_value (`pythia.load_layer`), attention.dense, mlp.dense_h_to_4h and mlp.dense_4h_to_h. Each is oriented m ≤ n and converted to float64.
- **Files.** The fp16 `pytorch_model*.bin` files, the only format published at every branch of all five repositories:
  - 6.9B and 12B publish no safetensors;
  - 1B and 1.4B also publish F32 safetensors;
  - 2.8B publishes F16 safetensors, as one file or two shards depending on the branch.

  Stage 1 read F32 safetensors for 70M to 410M; A4.6 (ii) read fp16 `.bin` files. A9.4 checks that the format does not change a gate decision.

### A9.2 Thresholds

- **2048 × 2048 and 2048 × 8192** (Pythia-1B and 1.4B) use the existing thresholds in `results/synthetic/regime_thresholds_olmo_1b.json`. These were derived before any OLMo gate was evaluated (A4.6 (iii)) and before any Pythia-1B or 1.4B weight was read.
- **The six new shapes** use the A1.5 procedure, run as `derive_regime_thresholds.py --shapes 2560x2560 2560x10240 4096x4096 4096x16384 5120x5120 5120x20480`:
  - 1000 simulated matrices per shape, Gaussian noise plus the same 6 spikes;
  - the 99th percentile, with its order-statistic 95% CI;
  - one generator per shape, seeded 0 plus the shape's position in that list.

  Output: `results/synthetic/regime_thresholds_pythia_large.json`. A shape may run as its own job, with its own seed, and may be split into resumable runs that save and restore the generator state exactly. Either way it draws the same random stream as one uninterrupted run.
- **Order.** A shape's thresholds are committed and pushed before any gate runs on a matrix of that shape. The gate code refuses to run if a shape's threshold is missing (A2.3 (i)).
- **Fallback.** The budget is 48 hours of wall time per shape.
  - If a shape's 1000 simulations cannot finish within it, that shape uses 500 simulations instead, from the same seed, and reports the 99th percentile with its order-statistic 95% CI.
  - The fallback is recorded for each affected shape.
  - For a shape that used the fallback, a trained matrix whose statistic lies inside that CI counts as **undecided**. For gate (a) under H6 the statistic is the best-case KS; under H7 it is bulk KS at median σ̂.
  - Undecided matrices count as not failing for H6 and H7. This is the conservative choice.

### A9.3 Step-0 instrument check

On every matrix of each new Pythia model at step0, as in A2.1:
- the full-spectrum KS distance to MP;
- the number of singular values above TW99.

**Rule.** A model passes if both hold:
- every matrix has KS < 0.02;
- the number of matrices with at least one value above TW99 is at most the binomial 99th percentile at 1% per matrix: 4 of 96 (1B), 5 of 144 (1.4B), 6 of 192 (2.8B and 6.9B), 6 of 216 (12B).

**Consequence.** A model that fails its step-0 check does not count toward H6 or H7: it counts as not meeting them. Its gates are reported descriptively. The check is not part of either kill criterion otherwise.

**Also reported.** Each step-0 matrix's full-spectrum KS, and that KS divided by its shape's (a) threshold. The 0.02 bound is lenient at large shapes, where the (a) thresholds are well below it (0.00366 at 2048 × 2048).

### A9.4 Format check, before any H6 or H7 data is read

**Checkpoint.** Pythia-1B step36000. It is a trained checkpoint, and neither H6 (step72000, step143000) nor H7 (step1000) uses it.

**Procedure.** Every matrix is computed twice: from `model.safetensors` (F32) and from `pytorch_model.bin` (fp16), each converted to float64. Computed both ways:
- bulk KS at median σ̂;
- the best-case KS of A3.2;
- bulk IPR;
- the TW99 outlier count r;
- the (a), best-case (a) and (b) pass flags.

**Reported.** The largest absolute difference in bulk KS, best-case KS and bulk IPR, and the largest difference in r.

**Rule.** If any gate decision differs between the two files, the extension stops and the difference is reported before anything else is read. Otherwise the fp16 `.bin` files are used throughout (A9.1).

### A9.5 Hypothesis H6 (confirmatory): strong regime failure

**Prediction.** For each of Pythia-1B, 1.4B, 2.8B, 6.9B and 12B, at least 95% of trained matrices fail gate (a) under the A3.2 best-case σ at both step72000 and step143000.

**Count.** A matrix fails if its best-case KS (A3.2: grid, refinement and pass rule unchanged) exceeds its shape's (a) threshold at both checkpoints. Undecided matrices (A9.2) count as not failing. A matrix whose best-case optimum lies on the boundary of the σ/σ̂ search range counts as undecided, and so as not failing, because its true minimum may lie outside the range. The criterion requires at least:

| Model | 1B | 1.4B | 2.8B | 6.9B | 12B |
|---|---|---|---|---|---|
| Failing matrices | 92 of 96 | 137 of 144 | 183 of 192 | 183 of 192 | 206 of 216 |

**Kill criterion.** H6 fails if the criterion holds in fewer than 4 of the 5 models. A model that failed its step-0 check (A9.3) counts as not meeting it.

### A9.6 Hypothesis H7 (confirmatory): early onset

**Prediction.** For each of the five models, more than half of the matrices fail gate (a), at the median-based σ̂, at step1000.

**Count.** A matrix fails if its bulk KS (`bulk_ks`, A1.5) exceeds its shape's (a) threshold at step1000. Undecided matrices (A9.2) count as not failing. The criterion requires at least:

| Model | 1B | 1.4B | 2.8B | 6.9B | 12B |
|---|---|---|---|---|---|
| Failing matrices | 49 of 96 | 73 of 144 | 97 of 192 | 97 of 192 | 109 of 216 |

**Kill criterion.** H7 fails if the criterion holds in fewer than 4 of the 5 models. A model that failed its step-0 check (A9.3) counts as not meeting it.

**Why these two hypotheses.** Both were chosen because they can fail.
- *H6.* The best-case fit is lenient: it minimises KS over σ, which lowers KS under pure noise too (A3.2). The closest trained matrix so far was 1.09 times its threshold (410M, A4.1), and one PolyPythia matrix passed gate (a) at a trained checkpoint (410M seed 6, A7.2). A 95% bar can therefore be missed.
- *H7.* Onset timing in larger models is unknown. At step1000 the share of matrices failing (a) fell with size: 27 of 36 for 70M, 52 of 72 for 160M and 81 of 144 for 410M (A3.1).

Gates (b) and (c) are not part of H6 or H7. Bulk IPR and its pass flag are reported for every matrix.

### A9.7 Exploratory analyses, declared before running

These are descriptive. They reinstate no confirmatory claim for H1 to H3 or H5. They do not bear on H6 or H7, except through the restart rule in (v).

**(i) Trajectory, larger Pythia models.** For every matrix of the five models, at the six checkpoints of §4: bulk KS, bulk IPR, the TW99 outlier count r and the entry excess kurtosis, as A2.3 (ii). Reported:
- pass counts per type and checkpoint;
- per type, the first checkpoint at which more than half the layers fail (a), as A3.1.

**(ii) Early Pythia onset.** The statistics of (i) at step128, step256 and step512, for all five models. The cluster cost estimate allows all five: 145 GB of downloads and about 28 CPU-hours at the rates used to plan this extension. Reported: pass counts per type, and the first checkpoint, from step0 through step143000, at which more than half the matrices of each type fail (a).

**(iii) Best-case MP fit, all trained checkpoints.** The A3.2 statistic at every checkpoint after step0, with the optimal σ/σ̂, the bulk size and r at the optimum. The H6 counts at step72000 and step143000 are confirmatory (A9.5); the other checkpoints are exploratory. The interpretation fixed in A3.2 applies.

**(iv) Early-OLMo regime check.** `allenai/OLMo-1B-0724-hf` at all 31 published step branches after step0 up to step30000 (the first 2% of its 1,454,000 steps): every 1000 steps from step1000 to step30000, plus step4500.
- The statistics are those of A4.6 (iii), with the existing 2048-shape thresholds, plus the best-case KS of A3.2.
- Reported: pass counts per type and checkpoint, and the first checkpoint at which more than half the matrices fail (a), per type and over all 112.
- The step-0 copies of A7.1 affect the step0 reference only.

**(v) Integrity.**
- *Copies.* At step0 of each new Pythia model, every tensor is hashed (SHA-256 of its raw bytes) to detect exact copies. Scaled copies are flagged by correlation on a fixed sketch of 200,000 entry positions, as in A7.1.
- *Restarts.* For every matrix at step1000, step72000 and step143000, the cosine with its own step0 is recorded, on the same sketch. This detects restarts as in A6.1. Cosines from a sketch are estimates, accurate to about 0.002.
- A copy found here is reported and changes no count. If a restart is detected at a checkpoint used by H6 (step72000 or step143000) or H7 (step1000), defined as a median sketch cosine with the matrix's own step0 above 0.9 across the model's non-output matrices (all types except attention.dense and mlp.dense_4h_to_h, as in A6.1), that model counts as not meeting the affected hypothesis, and the checkpoint is reported separately. This rule is fixed before any data is read.

**(vi) Scaling.** By model size (70M to 12B) and type, at step72000 and step143000, two quantities:
- bulk KS divided by its shape's (a) threshold;
- absolute bulk KS.

The thresholds shrink with dimension (from 0.01412 at 512 × 2048 to 0.00404 at 2048 × 8192), so the ratio partly grows mechanically. Both quantities are therefore reported, and neither is read alone as a trend in the weights.

### A9.8 Records, storage and procedure

- **Records.** The full per-matrix records keep every statistic above and every matrix's singular values. The committed summaries hold the counts and per-matrix statistics, as in earlier amendments.
- **Storage.** Each checkpoint is downloaded at its pinned commit, analysed and deleted (`scripts/streaming.py`). The total download is about 435 GB for Pythia (290 GB for the six §4 checkpoints, 145 GB for step128 to step512) and 159 GB for OLMo, plus about 6 GB for the format check.
- **Order of work.**
  1. This amendment and `hf_meta.json` are committed and pushed.
  2. The thresholds for the new shapes are derived, then committed and pushed (A9.2).
  3. The format check runs (A9.4).
  4. The step-0 checks run (A9.3).
  5. Everything else.

  Each step is run and reported, whatever its outcome.

**If H6, H7 or the exploratory results bear on claims in the paper, the paper is updated before posting, and the outcomes are reported whatever they are.**

### A9.9 Clarification of A9.7 (v), November 7, 2026

This clarifies A9.7 (v). It is written before any step1000, step72000 or step143000 weights of the five new Pythia models are read. It changes no hypothesis, threshold or decision rule.

**What had been read when this was written.**
- Everything listed in Amendment 9.
- Of the weights of the five new models, only the A9.4 format-check checkpoint, Pythia-1B step36000 (`results/extension/format_check.json`).

**Restart rule: the matrix set.** The "non-output matrices" of the A9.7 (v) restart rule are, read literally, the types other than attention.dense and mlp.dense_4h_to_h: Q, K, V and mlp.dense_h_to_4h, in every layer. That is 64 matrices for 1B, 96 for 1.4B, 128 for 2.8B and 6.9B, and 144 for 12B. A restart at a checkpoint is the median of these matrices' sketch cosines with their own step0 exceeding 0.9.
- **embed_in is excluded from the median.** A6.1 included it among its 13 matrices; here its cosine with its own step0 is reported descriptively only.

**Sketch positions.** For an m × n matrix, the 200,000 positions are `np.random.default_rng(0).integers(0, m, 200000)` then `.integers(0, n, 200000)`, from one generator per shape. A7.1 instead drew the positions of all shapes from a single `default_rng(0)` generator, in the order shapes were first met, so its positions for a shape depended on that order. The positions are fixed by shape alone and depend on no weight. The step-0 sketches are saved by `scripts/step0_extension.py` and reused on these positions at every later checkpoint.

### A9.10 File integrity on the Hub, November 9, 2026

This amendment is written after the A9.3 step-0 checks and before any step1000, step72000 or step143000 weights of the five new Pythia models are read. It adds an integrity rule for every remaining read. It changes no statistic, threshold, gate or hypothesis.

**What had been read when this was written.**
- Everything listed in Amendment 9 and in A9.9.
- Of the weights of the five new models, only:
  - the A9.4 format-check checkpoint, Pythia-1B step36000 (`model.safetensors` and `pytorch_model.bin`);
  - the A9.3 step-0 checkpoints of all five models, read from the A9.1 fp16 files: `pytorch_model.bin` for 1B, 1.4B and 2.8B, and the `.bin` shards for 6.9B and 12B.
- The A9.3 outcomes, including Pythia-2.8B's: all 192 matrices have full-spectrum KS ≥ 0.02 (largest 0.237), and no copies were found.
- Hugging Face discussion #7 on `EleutherAI/pythia-2.8b`, opened August 12 by a third party: "Stale model.safetensors on revision branches silently returns the same weights for many checkpoints". Its code was not run.
- The Pythia GitHub README (`EleutherAI/pythia`, `main`).
- Hugging Face metadata only, recorded in `results/extension/lfs_hash_audit.json`:
  - the LFS SHA-256 of every `.bin` and `.safetensors` file at the head of every branch of the five repositories (155 branches each);
  - `pytorch_model.bin.index.json` of Pythia-12B at step50000, step58000 and step143000.

  No weight bytes were fetched for this.

### A9.10.1 Hash audit

**Source of the finding.** The problem was found from a public third-party report and checked independently, as in A6.1.
- Discussion #7 describes the single `model.safetensors` of Pythia-2.8B.
- That the single `pytorch_model.bin` is also stale is our own finding, from the audit below.
- The report says no genuine file is published for about step26000 to step53000. That is wrong for the `.bin`, which is unique at step27000 to step52000.

**Method.** The audit compared LFS hashes across all 155 branches of each repository. `main` is left out, because the README states that `step143000` "corresponds exactly to the model checkpoint on the `main` branch". For 2.8B this statement does not hold: `main` carries the stale files described below.

**Findings.**
- **2.8B, single files.**
  - The `pytorch_model.bin` that A9.3 read at step0 (`36f0f93d1f5d…`) is the same file at 38 other branches: every published branch from step1 to step26000, plus step53000 and step103000. Among the A9.1 branches, step0, 128, 256, 512, 1000 and 8000 share it.
  - The single `model.safetensors` (`ab496f1c3fd7…`) is the same file at 76 branches, from step0 to step140000. Among the A9.1 branches, step0 to step36000 share it.
  - At step143000, both single files (`.safetensors` `462f2b960062…`, `.bin` `a294bfcf6ff2…`) are the same files as at step54000, step56000 to step59000 and step61000 to step64000.
- **2.8B, sharded safetensors.** Published from step0 to step25000 only. Every shard hash is unique.
- **1B.** step0 and step1 share both files (`.bin` `60882f824330…`, `.safetensors` `206bd095bd17…`). Every other A9.1 branch is unique in both formats.
- **1.4B and 6.9B.** Every file at every A9.1 branch is unique.
- **12B.**
  - At step143000, `.bin` shards 1 and 2 are the same files as at step50000 and step58000. Shard 3 is the same file as at step58000.
  - Every other A9.1 branch is unique.
  - The step50000 index assigns layer 30's mlp.dense_h_to_4h to shard 2, but the step143000 index puts it in shard 3, so step50000's index does not match the shard-2 file it carries. This is recorded as an observation. It decides nothing; the provenance test below does.
- **Format check.** Both Pythia-1B step36000 files read by A9.4 are unique. A9.4 stands.

**Formats with hashes unique to their branch, at the A9.1 branches.**

| Model | step0 | 128 | 256 | 512 | 1000 | 8000 | 36000 | 72000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|
| 1B | none | both | both | both | both | both | both | both | both |
| 1.4B | both | both | both | both | both | both | both | both | both |
| 2.8B | st shards | st shards | st shards | st shards | st shards | st shards | `.bin` | both single | none |
| 6.9B | shards | shards | shards | shards | shards | shards | shards | shards | shards |
| 12B | shards | shards | shards | shards | shards | shards | shards | shards | none |

"Both" means the fp16 `.bin` and the F32 safetensors. "St shards" means the F16 sharded safetensors. For 6.9B and 12B, "shards" means the fp16 `.bin` shards, their only format.

### A9.10.2 Integrity rule for every remaining read

**Revision before data.** A first wording of this rule made every checkpoint with a shared file invalid. The hash audit showed that this wording would make H6 undecidable. It would make 12B step143000 invalid, so at most 3 of the 5 models could meet H6, and the outcome would follow from how files were uploaded rather than from the weights. The rule was therefore replaced by the provenance test below, before any H6 or H7 weights were read.

**Unique files.** A checkpoint whose chosen file has a hash unique across all branches is valid.
- The A9.1 fp16 `.bin` is used.
- If the `.bin` is not unique but another published format at that branch is, that format is used instead, checked as A9.4 checked formats.

**Provenance test for shared files.** This applies where the only available file at a needed checkpoint is shared with other branches.
- For each branch that carries the file, the median cosine is computed between that file and each immediate neighbour checkpoint whose own files are unique.
  - A neighbour is the branch ±1000 steps away, or the nearest published branch where that one does not exist.
  - The cosine uses the A9.9 sketch positions, over the A9.9 restart matrix set (Q, K, V and mlp.dense_h_to_4h) contained in that file. Each matrix is compared with the same (type, layer) at the neighbour.
- **Assignment.** For each branch carrying the file, its best-neighbour distance is d = 1 − (the largest median cosine over its eligible neighbours). The file is genuine at the branch with the smallest d, provided both of these hold:
  - (i) that branch's largest median cosine exceeds 0.99;
  - (ii) its d is at most one fifth of the d of every other branch carrying the file.

  It is stale at every other branch.
- **Why the relative condition.** A file at its true checkpoint should match a neighbour 1000 steps away far more closely than a checkpoint tens of thousands of steps away matches its neighbours, whatever the absolute cosines turn out to be. Both conditions are fixed before any file in the test is read.
- Only cosine similarity is computed. No spectral, gate or regime statistic is computed on any file during this test.
- **Recorded.** Every candidate branch's per-neighbour median cosines and its d are recorded, whatever the result.
- **Invalid checkpoints.** If either condition fails, the checkpoint is invalid. A needed checkpoint is also invalid if any of its files is assigned to another branch. A model with an invalid H6 or H7 checkpoint counts as not meeting that hypothesis.

**Enforcement.** The download code checks each file's LFS hash against `lfs_hash_audit.json`. It uses a shared file only at the branch the provenance test assigned it to.

**Where the test applies now.** Among the H6 and H7 checkpoints of the models still counted, only 12B step143000 needs the test, for its three shards.
- Shards 1 and 2: step50000 (neighbours step49000, step51000), step58000 (step57000, step59000) and step143000 (step142000).
- Shard 3: step58000 and step143000.
- Every one of these neighbours has unique files.

**1B step0.** step0 and step1 share both files. 1B passed A9.3, which is consistent with an initialization. Pythia's learning-rate warmup may leave the weights unchanged after the first update. The file is accepted as step0's and is used as the A9.7 (v) restart reference.

### A9.10.3 Pythia-2.8B

- Under A9.3, 2.8B counts as not meeting H6 and H7. This is unchanged.
- It is analysed from verified files only: files unique to their branch, or assigned to it by the provenance test.
  - Step0 is analysed from the sharded safetensors, which are unique there.
  - Its other checkpoints are analysed where a verified file exists.
- These analyses are an exploratory replication only. They are reported separately and never count toward H6 or H7.

### A9.10.4 Context for the 6.9B and 12B step-0 results

The Pythia README (section "Erata") states: "the 6.9B and 12B models accidentially used a different initializaiton due to not having the initialization value specified in the config file." This is recorded as context for their A9.3 results. It changes no rule.

### A9.11 Restart rule revised, November 13, 2026

This amendment revises the A9.7 (v) restart definition, as clarified in A9.9. It is written before any regime statistic, gate result or restart cosine of the five new models has been computed at step1000, step72000 or step143000, and before any of their weights at step1000 or later has been read, apart from the A9.10.2 provenance test on 12B step143000 described below. It changes no statistic, threshold, gate, count or hypothesis.

**What had been read when this was written.**
- Everything listed in A9.10.
- The A9.10.2 provenance test for Pythia-12B step143000 (`results/extension/provenance_12b_step143000.json`, verdict VALID).
  - It read the three step143000 `.bin` shards and the shards of 12B step49000, step51000, step57000, step59000 and step142000.
  - It computed only sketch cosines between those checkpoints. It computed no cosine with step0, and no regime, gate or H6/H7 statistic.
- The A9.3 step-0 results of all five models, committed in `results/extension/step0_check_*.json` and `integrity_step0_*.json`.
  - 1B, 1.4B, 6.9B and 12B pass.
  - 2.8B fails: all 192 matrices have KS ≥ 0.02.
- Hugging Face metadata for `allenai/OLMo-1B-0724-hf`, recorded in `results/extension/lfs_hash_audit_olmo.json`: the LFS SHA-256 of every weight file at every branch. No weight bytes were fetched.
- A check of the restart rule on the Stage 1 models, `results/extension/restart_rule_stage1_check.json` (`scripts/restart_rule_stage1_check.py`).
  - Models: Pythia-70M, 160M and 410M, seed 0.
  - Data: the locally cached F32 safetensors read in Stage 1, at step0, step1000, step8000, step36000, step72000 and step143000. No earlier checkpoints were cached.
  - Computed: each A9.9 restart-set matrix's sketch cosine with its own step0, on the A9.9 positions, and the median over the set. No weights of Pythia-1B to 12B were read, and no regime, gate or H7 statistic was computed.

### A9.11.1 The A9.7 (v) rule flags normal warmup as a restart

Median sketch cosine with own step0, over the A9.9 restart set (range in brackets):

| Model | step1000 | step8000 | step36000 | step72000 | step143000 |
|---|---|---|---|---|---|
| 70M | **0.939** [0.74, 0.98] | 0.334 | 0.167 | 0.130 | 0.116 |
| 160M | **0.970** [0.83, 0.99] | 0.426 | 0.176 | 0.132 | 0.116 |
| 410M | **0.987** [0.93, 1.00] | 0.633 | 0.259 | 0.185 | 0.160 |

- At step1000, all three medians exceed 0.9. The A9.7 (v) rule would therefore record a restart in each model.
- None of these runs restarted. The cosine falls steadily from step0 through step143000 in all three.
- At step1000 the runs are still in their learning-rate warmup. The weights are still close to their initialization, and the closeness grows with model size.
- The five new models are larger, so the first wording would almost certainly flag every one of them at step1000. Each would then count as not meeting H7, and H7 would fail by rule rather than by the data.
- This is the same problem as with the first wording of A9.10.2.
- At step72000 and step143000, the medians (0.12 to 0.19) are far below 0.9, so the first wording would not misfire for H6.

### A9.11.2 Revised restart definition

The rule is revised for this reason, before any step1000 or later weights of the new models are read. It replaces the restart definition of A9.7 (v) and A9.9; everything else in A9.7 (v) and A9.9 stands, including the matrix set, the sketch positions and the consequences.

**Definition.** A checkpoint is a restart if both hold:
- (i) its median sketch cosine with step0 exceeds 0.9;
- (ii) that median exceeds the median cosine with step0 of the previous analysed checkpoint of the same model by more than 0.05. The previous checkpoint is step512 for step1000, step36000 for step72000, and step72000 for step143000.

That is, the weights jump back toward their initialization.

**What the revision adds.**
- The cosine with step0 is also computed at step512 and step36000, on the same sketch, as a reference for (ii).
- These two checkpoints are already among the nine A9.1 checkpoints, so nothing new is downloaded.

**Checks against known cases.**
- **The A6.1 restarts.** PolyPythia 410M seeds 3 and 4 went from about 0.19 before the restart to 0.975 and 0.996 after it. Both conditions hold, so both still count as restarts.
- **The Stage 1 runs.** The cosine falls from each checkpoint to the next, so condition (ii) never holds and none counts as a restart.
  - The step512 → step1000 comparison could not be checked on the Stage 1 models, because step512 is not cached locally.

**Limitation.** A restart from step0 within the first few hundred steps would leave the cosine almost unchanged. Neither wording of the rule can tell such a restart from slow early training.

### A9.11.3 OLMo hash audit

`scripts/lfs_hash_audit.py` listed every weight file at all 1,447 branches of `allenai/OLMo-1B-0724-hf`. No weight-file hash appears at more than one branch, `main` excluded. `main`'s own two shards appear at no step branch either.

At the 32 early branches (step0 and the 31 of A9.7 (iv)), every commit and file size equals `hf_meta.json`, and every shard is unique to its branch. Under A9.10.2, all 31 A9.7 (iv) checkpoints are read from their own safetensors shards, and no provenance test is needed.

## Amendment 10 — November 14, 2026

Everything above this line, including Amendments 1 to 9, is unchanged. This amendment records the outcomes of H6 and H7 and summarises the A9.7 exploratory results of the counted models and of early OLMo. It changes no rule, threshold, count or hypothesis. The Pythia-2.8B exploratory replication (A9.10.3) is still running and is not part of this record; it will be reported in a later amendment.

**What had been read when this was written.**
- Everything listed in A9.10 and A9.11.
- The A9.10.2 (as A9.4) format check for Pythia-2.8B step72000 (`results/extension/format_check_2.8b.json`, verdict PASS). The two formats gave identical statistics for all 192 matrices, so no gate decision differed.
- The main-run records of A9.8 step 5: 36 records for Pythia-1B, 1.4B, 6.9B and 12B, each at the nine A9.1 checkpoints (`results/extension/ext_<model>_<rev>.json`), and the 31 early-OLMo records of A9.7 (iv) (`results/extension/olmo_early_<rev>.json`), with their Slurm logs.
  - All were computed with code commit `9ba045d`. No analysis code has changed since then.
  - Before commit, `scripts/verify_main_run.py` checked every record and log:
    - commits against `hf_meta.json` and the LFS audit, and files against the A9.10.2 selection;
    - thresholds, the matrix set, every pass flag against its statistic, and the pass counts;
    - the restart cosines, and the step-0 A9.3 rerun;
    - each log's task, logged hashes and exit status.

    It found no problem.
- The outputs of `scripts/h6_h7.py` (`results/extension/h6_h7.json`), `scripts/extension_summary.py` (`summary_extension.json`) and `scripts/olmo_early.py --summarize` (`summary_olmo_early.json`).

**Checkpoint validity (A9.10.2).**
- 35 of the 36 counted checkpoints were read from fp16 `.bin` files unique to their branch.
- 12B step143000 was read from the files its provenance test assigned to it (`provenance_12b_step143000.json`, VALID).
- 1B step0 was read from the file shared with step1 only, accepted as step0's under A9.10.2.
- All 31 early-OLMo checkpoints were read from shards unique to their branch.
- No counted checkpoint is invalid, and no model lost a hypothesis for an integrity reason.
- Every step-0 rerun reproduced its committed A9.3 sketch exactly, with no difference in step-0 KS.

### A10.1 H6 outcome: supported

The criterion of A9.5 holds in 4 of the 5 models:

| Model | Failing best-case (a) at step72000 and step143000 | Required | Criterion |
|---|---|---|---|
| 1B | 95 of 96 | 92 | holds |
| 1.4B | 144 of 144 | 137 | holds |
| 2.8B | not counted | 183 | not met (A9.3 FAIL; A9.10.3) |
| 6.9B | 192 of 192 | 183 | holds |
| 12B | 216 of 216 | 206 | holds |

**H6 is supported.** The kill criterion needs at least 4 of 5. Because 2.8B counts as not meeting H6, a single further failure among the other four would have killed it.

- **Undecided matrices.** None (A9.2, A9.5).
  - No shape needed the 500-simulation fallback.
  - No best-case optimum lies on the boundary of the σ/σ̂ search range at step72000 or step143000. In fact none does at any checkpoint after step0.
- **The one non-failing matrix.** 1B attention.dense, layer 15. Its best-case KS is 0.98 times its threshold at step72000 and 0.95 times at step143000, so it passes best-case (a) at both. Its optima are not on the grid edge.
- **The closest failing matrices.** The smallest best-case KS over threshold among failing matrices is 2.19 (1B), 1.87 (1.4B), 6.04 (6.9B) and 8.25 (12B).
- **Restart check (A9.11.2).** No checkpoint is a restart. At step72000 and step143000 every median cosine with step0 is below 0.9, so condition (i) fails. The median also falls at every step:

| Model | step36000 | step72000 | step143000 |
|---|---|---|---|
| 1B | 0.294 | 0.228 | 0.205 |
| 1.4B | 0.334 | 0.245 | 0.216 |
| 6.9B | 0.612 | 0.466 | 0.420 |
| 12B | 0.623 | 0.477 | 0.429 |

### A10.2 H7 outcome: fails

The criterion of A9.6 holds in 2 of the 5 models:

| Model | Failing (a) at step1000 | Required | Criterion |
|---|---|---|---|
| 1B | 72 of 96 | 49 | holds |
| 1.4B | 104 of 144 | 73 | holds |
| 2.8B | not counted | 97 | not met (A9.3 FAIL; A9.10.3) |
| 6.9B | 65 of 192 | 97 | not met, 32 short |
| 12B | 72 of 216 | 109 | not met, 37 short |

**H7 fails.** It holds in fewer than 4 of 5 models.

- **Undecided matrices.** None, for the same reasons as in A10.1.
- **Not a near miss.** In 6.9B no matrix is within 5% of its threshold at step1000, and in 12B three are. No reassignment of near-threshold matrices could close either gap.
- **Restart check (A9.11.2).** No step1000 checkpoint is a restart. Condition (i) holds in every model, but in each the median fell from step512, so condition (ii) fails:

| Model | step512 | step1000 | Rise |
|---|---|---|---|
| 1B | 0.997 | 0.986 | −0.011 |
| 1.4B | 0.998 | 0.990 | −0.008 |
| 6.9B | 1.000 | 0.999 | −0.001 |
| 12B | 1.000 | 0.999 | −0.001 |

  Under the first wording of A9.7 (v), all four models would have been recorded as restarts at step1000, and so as not meeting H7 (A9.11.1). Under that wording H7 would also have failed, with 0 of 5 instead of 2 of 5.
- **Which matrices fail.** This is descriptive.
  - In 6.9B and 12B at step1000, the failing matrices are all 32 (6.9B) or 36 (12B) attention.dense matrices, all mlp.dense_4h_to_h matrices, and in 6.9B one Q.
  - Every other Q, K, V and mlp.dense_h_to_4h matrix in these two models still passes (a).
  - In 1B and 1.4B at step1000, nearly all Q, K and output-projection matrices fail. V largely passes (2 of 16 and 1 of 24 fail). mlp.dense_h_to_4h fails in 12 of 16 (1B) and 12 of 24 (1.4B).

**Size and initialization are confounded.** The two models that do not meet H7, 6.9B and 12B, are also the two that used a different initialization (A9.10.4, the Pythia README erratum). This record cannot separate an effect of size from an effect of initialization on onset timing.
- Both models passed A9.3, so their step-0 matrices fit the reference.
- At step1000 their weights are closer to step0 (median cosine 0.999) than those of 1B and 1.4B (0.986 and 0.990).

### A10.3 How these outcomes were decided

Both outcomes follow from the rules of A9.5 and A9.6. They are counted as A9.2, A9.5 and A9.6 define, with checkpoint validity under A9.10.2, 2.8B treated under A9.3 and A9.10.3, and the restart definition of A9.11.2.
- Every one of these rules, including the two revisions, was committed before any step1000 or later weight of the five new models was read. The one exception is the A9.10.2 provenance test on 12B step143000, which computed only cosines between checkpoints.
  - A9.10 (`d36ae6d`, November 9) revised the file-integrity rule.
  - A9.11 (`5ba20b0`, November 13, 09:20) revised the restart rule.
- The code that applies them was committed at `c3a7878` (09:30) and `9ba045d` (09:40). The jobs began at 09:50.
- No rule, threshold, count, code or hypothesis was changed after the data were read.
- `scripts/h6_h7.py` was run once on the committed records. An independent recount from the records gave the same counts.

### A10.4 Exploratory results (A9.7), descriptive only

None of these bears on H6 or H7, and none is a confirmatory claim.

**(i)–(ii) Onset, all nine checkpoints.**
- **Steps 0 to 256.** Nearly every matrix passes (a) in every model. At step256, 1B passes 95 of 96 and 1.4B 143 of 144, and the other models pass all.
- **Step512.** The first failures appear, concentrated in the output projections, attention.dense and mlp.dense_4h_to_h:

  | Model | attention.dense failing | mlp.dense_4h_to_h failing |
  |---|---|---|
  | 1B | 15 of 16 | 15 of 16 |
  | 1.4B | 24 of 24 | 24 of 24 |
  | 6.9B | 14 of 32 | 3 of 32 |
  | 12B | 36 of 36 | 35 of 36 |

  Q, K, V and mlp.dense_h_to_4h still almost all pass.
- **Order.** The output projections lead in every model.
  - In 1B and 1.4B, Q and K follow by step1000.
  - In 6.9B and 12B, Q, K, V and mlp.dense_h_to_4h hold until step1000 and fail by step8000.
  - V never crosses earlier than any other type. It crosses at step8000 in every model: last in 1B, tied with mlp.dense_h_to_4h in 1.4B, and tied with Q, K and mlp.dense_h_to_4h in 6.9B and 12B.
- **First checkpoint with more than half the layers failing (a), of all nine:**

  | Model | attention.dense | mlp.dense_4h_to_h | Q | K | V | mlp.dense_h_to_4h |
  |---|---|---|---|---|---|---|
  | 1B | step512 | step512 | step1000 | step1000 | step8000 | step1000 |
  | 1.4B | step512 | step512 | step1000 | step1000 | step8000 | step8000 |
  | 6.9B | step1000 | step1000 | step8000 | step8000 | step8000 | step8000 |
  | 12B | step512 | step512 | step8000 | step8000 | step8000 | step8000 |

- **Step8000 onward.** No matrix in any of the four models passes (a), except one 6.9B V at step8000.
- **Gate (b).** Gate (b) continues to pass for many trained matrices, as in Stage 1. At step143000 it passes for 27, 48, 49 and 55 matrices in 1B, 1.4B, 6.9B and 12B.

**(iii) Best-case fit.**
- **Grid edge.** No best-case optimum lies on the edge of the σ/σ̂ grid at any checkpoint after step0 of any counted model.
- **Optimal σ/σ̂.** The median, averaged over types, falls from about 1.00 at step512 to:

  | Model | Median σ/σ̂ at step143000 |
  |---|---|
  | 1B | 0.84 |
  | 1.4B | 0.84 |
  | 6.9B | 0.87 |
  | 12B | 0.86 |

  Per-type medians range from 0.69 to 0.95.
- **Passes.**
  - Best-case (a) still passes most matrices at step1000 in 1B and 1.4B: 64 of 96 and 96 of 144.
  - In 6.9B and 12B at step1000, best-case (a) passes almost only the matrices that already pass (a) at σ̂: 130 against 127 (6.9B), and 144 against 144 (12B).
  - From step8000 onward, at most 3 matrices per model per checkpoint pass best-case (a).

**(iv) Early OLMo-1B-0724.**
- Over the 31 checkpoints from step1000 (2B tokens) to step30000 (62B tokens), passes of (a) fall from 92 of 112 at step1000 to 0 from step17000 (35B tokens) onward.
- The first checkpoint at which more than half the matrices of a type fail (a):

  | Type | First checkpoint |
  |---|---|
  | down | step1000 (16 of 16 fail) |
  | o, gate | step3000 |
  | v | step4000 |
  | up | step4500 |
  | q | step6000 |
  | k | step8000 |
  | all types pooled | step4000 |

- As in Pythia, the output projections (down, o) lead. Unlike Pythia, q and k are the last types to cross, not v.

**(vi) Scaling, 70M to 12B.**
- The median over layers of bulk KS divided by its (a) threshold, at step143000, rises with size:

  | Model | KS / threshold, range over types |
  |---|---|
  | 70M | 5.1–10.4 |
  | 160M | 7.9–14.0 |
  | 410M | 7.4–13.6 |
  | 1B | 12.8–20.0 |
  | 1.4B | 12.3–20.9 |
  | 6.9B | 22.3–39.5 |
  | 12B | 30.2–51.6 |

- **Caveat.** The absolute median bulk KS does not rise with size.
  - Over the six types it is 0.047–0.079 (1B), 0.045–0.079 (1.4B), 0.043–0.080 (6.9B) and 0.045–0.086 (12B), roughly constant across these four models.
  - It is 0.065–0.133 (70M), 0.070–0.124 (160M) and 0.053–0.097 (410M).
  - The (a) threshold shrinks as the matrix dimension grows:

    | Model | (a) KS threshold |
    |---|---|
    | 70M | 0.0128–0.0141 |
    | 410M | 0.0071–0.0078 |
    | 1B, 1.4B | 0.0037–0.0040 |
    | 6.9B | 0.0019–0.0020 |
    | 12B | 0.0015–0.0017 |
  - The rise in the ratio therefore reflects mainly the finer resolution of the test at larger shapes, not a larger departure of the spectrum. Neither quantity is evidence that larger models depart further from the reference.

**Integrity.**
- Every counted checkpoint is valid under A9.10.2, read as recorded above.
- The A9.10.1 audit found stale files at Pythia-2.8B. It also found shared files at 12B step143000, which the provenance test resolved. The OLMo audit found no shared file (A9.11.3).
- The 2.8B step-0 failure of A9.3 is consistent with its stale `.bin` (A9.10.3). The 2.8B analyses from verified files are the exploratory replication still running.

### A10.5 What remains

- The Pythia-2.8B exploratory replication (A9.10.3) will be recorded in a later amendment.
  - It is reported separately and cannot change A10.1 or A10.2.
  - 2.8B step143000 has no verified file. Its files are shared with other branches, and no provenance test was run for it, because A9.10.2 required one only for the counted models. Under A9.10.3 it is therefore not analysed, and the replication has no step72000–step143000 pair.
- A9.7 (v) asks for the restart cosines. They are recorded in A10.1 and A10.2. No restart was found, so no checkpoint is reported separately.

## Amendment 11 — November 14, 2026

Everything above this line, including Amendments 1 to 10, is unchanged. This amendment declares three exploratory analyses before any of them is run. It states in advance how each result will be interpreted.

These analyses are exploratory, and they change no earlier verdict:
- H1 to H3 stay withdrawn (A2.2, A3.1).
- H5 stays failed (A5.2).
- H6 stays supported, and H7 stays failed (A10).

Their only role is to scope what the gate-(a) failure of trained weights can be taken to mean.

**What had been read when this was written.**
- Everything listed in Amendment 10.
- Two referee reports on the paper. They raise the question that A11.1 tests: whether gate (a) fails because the background departs from MP, or only because the signal rank of trained matrices is far above the six spikes the thresholds were calibrated with.
- Values computed from committed records only, for a factual audit of the paper. No weight was read.
  - **TW99 outlier counts.** From `results/stage1/summary_trajectory_*.json` and `results/extension/ext_*_{step72000,step143000}.json`. The per-shape percentiles of r/m used below, at step72000 and step143000 together:

    | Shape (source) | 10th | 50th | 90th |
    |---|---|---|---|
    | 768 × 768 (160M) | 0.080 | 0.130 | 0.218 |
    | 768 × 3072 (160M) | 0.057 | 0.105 | 0.127 |
    | 2048 × 2048 (1B, 1.4B) | 0.042 | 0.102 | 0.133 |
    | 2048 × 8192 (1B, 1.4B) | 0.041 | 0.109 | 0.132 |
    | 5120 × 5120 (12B) | 0.066 | 0.104 | 0.140 |
    | 5120 × 20480 (12B) | 0.089 | 0.122 | 0.148 |

  - **Best-case optima.** The optimal σ/σ̂, the bulk size and r at the optimum, from `results/stage1/summary_best_mp_fit.json` and the extension records.
  - **Trap ratios.** The `bottom_obs`, `bottom_null_hi` and `obs_over_floor` values in `results/synthetic/synthetic_validation_rho.json` and `results/exploratory/trap_real_data.json`.
  - **Draw-level H5 values.** From `results/h5/draw_level.json`.
- The Pythia-2.8B exploratory records (A9.10.3) had not been read when this was written.
- No control matrix (A11.1) had been simulated. No ECDF curve (A11.2) and no fixed-fraction statistic (A11.3) had been computed.

### A11.0 Audit note: best-case optima at the boundary of the search

A3.2 searches σ/σ̂ over a 401-point geometric grid from 0.25 to 2, plus 1, and refines around the coarse minimum with 201 evenly spaced points. A9.5 counts a matrix as undecided for H6 if its best-case optimum "lies on the boundary of the σ/σ̂ search range". The code implemented this as an exact test, `ratio <= GRID[0] or ratio >= GRID[-1]`, applied after refinement. A refined optimum a hair above 0.25 therefore escaped it.

**Revised definition, for reporting.** An optimum is at the boundary if it lies within the first grid step above σ/σ̂ = 0.25, that is, at or below the first grid point, σ/σ̂ ≤ 0.251303. The same holds at the upper end, within the last step below 2. There, no optimum lies in either record set.

Under this definition, the boundary optima are as follows (best-case KS divided by the threshold in brackets).

**Pythia-12B, three cases.** All are attention.dense:
- layer 35 at step72000: 0.250463 (22.1);
- layer 34 at step143000: 0.250026 (30.2);
- layer 35 at step143000: 0.250208 (40.5).

**Stage 1, ten cases** (`results/stage1/summary_best_mp_fit.json`):

| Model | Matrix | Checkpoint | σ/σ̂ | Best-case KS / threshold |
|---|---|---|---|---|
| 70M | attention.dense/2 | step72000 | 0.251303 | 3.26 |
| 70M | attention.dense/3 | step72000 | 0.251303 | 3.82 |
| 70M | Q/4 | step72000 | 0.251303 | 4.40 |
| 70M | K/4 | step143000 | 0.25 | 5.24 |
| 70M | Q/5 | step143000 | 0.250704 | 5.60 |
| 160M | Q/10 | step72000 | 0.25 | 7.88 |
| 160M | K/4 | step143000 | 0.25 | 5.54 |
| 160M | V/8 | step143000 | 0.25 | 5.36 |
| 160M | V/9 | step143000 | 0.25 | 6.39 |
| 160M | Q/10 | step143000 | 0.251303 | 8.45 |

The five at exactly 0.25 are the five that the paper reports at the lower edge of the search. Even these ten remain 3.26 to 8.45 times their thresholds.

**Consequence for H6.** Counting the two 12B matrices with a boundary optimum at either H6 checkpoint as undecided (attention.dense/34 and /35), 12B's H6 count becomes 214 of 216, against 206 required. 12B still meets the criterion, so H6 is unchanged (A10.1). No other counted model has a boundary optimum.

**Scope of A10.** The A10 statements that no best-case optimum lies on the edge of the search hold only under the exact-equality rule. Under the definition above they do not. This note corrects the record. It changes no verdict.

### A11.1 Rank-matched Gaussian control

**Question.** Does gate (a) fail on matrices that are exactly Gaussian noise plus a high-rank signal? If so, the failure of trained weights need not reflect a non-MP background.

**Matrices.** Y = X + Z, built as follows.
- Z has i.i.d. N(0, 1/n) entries, so σ = 1.
- X = U diag(x) Vᵀ, with U (m × r) and V (n × r) Haar-random orthonormal.
- Each matrix is oriented m ≤ n.

The noise is Gaussian by construction, so the background is MP up to finite-size effects.

**Shapes.** Six: m × m and m × 4m, at m = 768, 2048 and 5120.
- These are the 160M, 1B/1.4B/OLMo and 12B shapes, which already have committed (a) and (b) thresholds (`regime_thresholds.json`, `regime_thresholds_olmo_1b.json`, `regime_thresholds_pythia_large.json`).
- No new threshold is derived.

**Signal rank.** r = round(q · m), with q taken from the table above for that shape: its 10th, 50th and 90th percentile. That gives three ranks per shape.

**Spike strengths.** In units of the BBP threshold x_c = β^{1/4}, with β = m/n. Two families, both run:

- **(S1) Spread, fixed in advance.** log₁₀(x/x_c) is uniform on [log₁₀ 0.5, log₁₀ 4].
  - About a third of the spikes fall below the threshold, where they leave no outlier but perturb the bulk.
  - The rest lie above it, up to 4 x_c.
- **(S2) Empirical, matched to real outliers.** Before any control matrix is simulated, x̂ is computed for every singular value above λ₊ of every step-143000 matrix of the matching shape.
  - x̂ comes from the BBP inversion at σ̂ (`rmt.spiked.signal_from_observed`, with x_c from `rmt.spiked.bbp_threshold`), using singular values already stored in `ext_<model>_step143000_full.json` (1B, 12B) and the Stage 1 caches (160M).
  - Its quantiles are committed with a summary before simulation.
  - In each control matrix, r strengths are resampled with replacement from that shape's x̂ values.
  - x̂ comes from the BBP inversion applied to real matrices whose bulk is not MP, so the strengths are approximate. S2 matches the observed outlier positions, not the true signal strengths.
  - S2 is not a free choice made after seeing control results. Its source and procedure are fixed here; only the numbers come from the records.

**Pipeline.** Unchanged code, against the existing thresholds:
- σ̂ from the median singular value (Eq. 2), τ₉₉, and bulk = values ≤ τ₉₉;
- bulk KS and gate (a);
- bulk IPR and gate (b);
- the A3.2 best-case search (same grid and refinement, bulk re-selected at each σ).

**Replicates and seeds.**
- 100 replicates per cell (shape × r level × strength family, 36 cells), 3,600 matrices in all.
- Matrix j of cell c uses `np.random.SeedSequence([11, c, j])`. This stream shares no seed with the threshold simulations (A1.5, A9.2).

**Reported per cell.**
- Pass rates for gate (a), best-case (a) and gate (b), with Wilson 95% intervals.
- The planted r/m and the observed r/m at σ̂ (TW99 count).
- The minimizing σ/σ̂ and the retained bulk fraction at the optimum: median and 10th–90th percentiles.

Trained matrices of the same shape are reported next to each cell, in the same r/m band: their observed r/m and their gate-(a) pass rate.

**Interpretation, fixed in advance.** The primary statistic is the gate-(a) pass rate at σ̂, per cell; best-case (a) is secondary. A cell's result is:
- **"mostly pass"** if the lower Wilson bound of its pass rate is at least 0.5 and the point estimate is at least 0.8;
- **"mostly fail"** if the upper Wilson bound is at most 0.5 and the point estimate is at most 0.2;
- **"intermediate"** otherwise.

Each outcome maps to a fixed claim:
1. **Controls mostly pass gate (a), while real weights fail.** This holds for every shape at the 50th-percentile r/m, and for at least the 10th-percentile r/m at every shape. The real-weight failure is then evidence of a departure beyond high-rank signal in a Gaussian background. The paper's claim stands: trained weights are inconsistent with an MP background, not only with six spikes.
2. **Controls mostly fail gate (a)** at the 50th-percentile r/m in most shapes (at least four of six). Gate (a) then cannot distinguish a non-MP background from high signal rank. The paper's claim is narrowed to "inconsistent with a low-rank spiked MP reference". No claim is made about the background.
3. **Anything else is intermediate.** Pass rates are reported per r/m and shape. The claim is scoped cell by cell: "departure beyond high-rank Gaussian signal" only where controls of matching shape and r/m mostly pass, and "inconsistent with a low-rank spiked reference" elsewhere.

These rules apply separately to S1 and S2. If S1 and S2 disagree, S2 decides the scoped claim, because it matches the real outlier strengths, and the disagreement is reported. Best-case (a) results are reported under the same labels but do not decide the claim.

### A11.2 Descriptive: signed ECDF − MP curves

For representative matrices, the signed difference F_emp(λ) − F_MP(λ) is plotted against normalized λ.
- **Matrices.** For each matrix type, the layer with the median bulk KS at step143000, in Pythia-160M, 1B and 12B.
- **Checkpoints.** step0; the first checkpoint at which that matrix fails gate (a); step143000.
- **Two scales.** At σ̂ and at its best-case σ.
- **Marked on each plot.** λ₋, λ₊ and τ₉₉, and the excluded fraction r/m.
- **Inputs.** Existing singular values only: the extension `*_full.json` files (on Explorer, `$RMT_ROOT/outputs`) and, for 160M, the cached Stage 1 weights. No new weights are downloaded.

This analysis is descriptive. It decides nothing.

### A11.3 Descriptive: fixed-retained-fraction sensitivity of gate (a)

Gate (a)'s bulk is defined by τ₉₉, so its membership moves with σ. This sensitivity analysis fixes the membership by rank instead.
- **Bulk.** For f ∈ {0.5, 0.6, 0.7, 0.8, 0.9}, the bulk is the ⌈f · m⌉ smallest normalized squared singular values.
- **Statistic.** The KS distance between the bulk's ECDF and the MP law truncated at its own f-quantile and renormalized, minimized over σ/σ̂ on the A3.2 grid.
- **Thresholds.** The 99th percentile of the same statistic over Gaussian-plus-six-spike matrices, computed the same way. That is 1,000 simulations per shape for m = 768 and 2048, and 200 for m = 4096 and 5120, with the order-statistic 95% CI. One simulated set serves all five values of f.
- **Matrices.** All step72000 and step143000 matrices of 160M (cached), 1B, 1.4B, 6.9B and 12B (from `*_full.json`).
- **Reported.** Pass counts per model, type and f.

This analysis is descriptive. It decides nothing.

### A11.4 Order and reporting

1. This amendment is committed and pushed.
2. The S2 x̂ summary is computed and committed.
3. A11.1 is run, then A11.2 and A11.3.

Every result is reported, whatever it is. The paper's claim about the regime failure is restated according to A11.1 before the revised paper is posted.

## Amendment 12 — November 16, 2026

Everything above this line, including Amendments 1 to 11, is unchanged. This amendment records the Pythia-2.8B exploratory replication of A9.10.3. It is descriptive only. Under A9.3 and A9.10.3, 2.8B counts as not meeting H6 and H7, and nothing here can change H6, H7 or any other verdict (A10, A11).

**What had been read when this was written.**
- Everything listed in Amendment 11.
- The eight Pythia-2.8B records of the exploratory taskset (`results/extension/ext_2.8b_{step0,step128,step256,step512,step1000,step8000,step36000,step72000}.json`), with their Slurm logs (`rmt-ext-11867575_0.out`, `rmt-ext-11867576_{1..7}.out`). They were computed with code commit `71fd106`, which has the same analysis code as the main run's `9ba045d`.
- `results/extension/summary_extension.json`, regenerated with these records. Its counted sections are unchanged.
- The H6/H7 analysis, recomputed in memory with these records present. Both verdicts and all counted models' counts are unchanged.
- The A11.1 S2 x̂ summaries for Pythia-160M, 1B and 12B (`results/extension/a11_xhat_{160m,1b,12b}.json`), computed and committed at `7cef29f`. They are BBP inversions of step-143000 singular values of those three models. They cannot affect anything recorded here, which concerns only Pythia-2.8B and no A11 statistic.
- No control matrix (A11.1), ECDF curve (A11.2) or fixed-fraction statistic (A11.3) had been computed.

### A12.1 Files read (A9.10.2)

Every record was checked before commit:
- its commit against `hf_meta.json` and the hash audit;
- its files against the A9.10.2 selection, and the hashes in its log against the audit;
- its thresholds, its 192 matrices, every pass flag against its statistic, the pass counts and the restart cosines.

No problem was found.

| Checkpoints | Files read | Basis |
|---|---|---|
| step0, step128, step256, step512, step1000, step8000 | F16 sharded safetensors (2 shards) | Unique to their branches; the alternative format of A9.10.2, permitted by the committed 2.8B format check (`format_check_2.8b.json`, PASS) |
| step36000, step72000 | fp16 `pytorch_model.bin` | Unique to their branches |
| step143000 | none | No published format at this branch has hashes unique to it, and no provenance test was run. It has no verified file and is not analysed (A9.10.3) |

### A12.2 The step-0 check, from the sharded files

The A9.3 statistics at step0, computed from the unique sharded safetensors:
- the largest full-spectrum KS distance is 0.0023, so all 192 matrices are below 0.02;
- one matrix has a value above TW99, against a binomial limit of 6 of 192.

The sharded step-0 files therefore look like an initialization by the A9.3 rule. All 192 matrices pass gate (a), and 191 pass gate (b).

The A9.3 result recorded in A9.10 stands. That check read the single `pytorch_model.bin`, which the audit found shared with 38 other branches, and failed, with all 192 matrices at KS ≥ 0.02 (largest 0.237). A9.3 decides by the file it read, so 2.8B still counts as not meeting H6 and H7. The two results are consistent with the account in A9.10.3 that the single `.bin` is stale.

### A12.3 Onset by type

Matrices passing gate (a), per type (32 layers each):

| Checkpoint | Q | K | V | attn. output | MLP up | MLP down | All (of 192) |
|---|---|---|---|---|---|---|---|
| step0 | 32 | 32 | 32 | 32 | 32 | 32 | 192 |
| step128 | 32 | 32 | 32 | 32 | 32 | 32 | 192 |
| step256 | 32 | 32 | 32 | 30 | 32 | 32 | 190 |
| step512 | 32 | 32 | 32 | 0 | 32 | 0 | 128 |
| step1000 | 3 | 9 | 32 | 0 | 11 | 0 | 55 |
| step8000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| step36000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| step72000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- **First failures.** The output projections fail first: two attention-output matrices at step256. By step512, all 32 attention-output and all 32 MLP-down matrices fail.
- **Then Q, K and MLP up.** A majority of each fails at step1000.
- **V last.** V still passes everywhere at step1000 and fails everywhere at step8000.
- **First majority-failing checkpoint, by type:**
  - step512: attention output, MLP down;
  - step1000: Q, K, MLP up;
  - step8000: V.
- **From step8000 on,** no matrix passes gate (a).
- **Step1000 count.** 137 of 192 matrices fail gate (a). That would exceed H7's required 97, but 2.8B is not counted, so this has no bearing on H7.
- **Order.** The output projections lead, Q and K follow by step1000, and V is last. This is the order seen in Pythia-1B and 1.4B (A10.4).
- **Initialization.** 2.8B is not among the models that the Pythia README names as using a different initialization (A9.10.4, which names 6.9B and 12B). These are observations only: one model cannot separate size from initialization.

### A12.4 Best-case fit

At every trained checkpoint after step0, by gate (a) under the A3.2 best-case σ:

| Checkpoint | Passing best-case (a) | Median optimal σ/σ̂ | Median retained bulk fraction (min) |
|---|---|---|---|
| step128 | 192 | 1.000 | 1.000 (0.997) |
| step256 | 192 | 1.000 | 1.000 (0.988) |
| step512 | 147 | 0.998 | 0.998 (0.957) |
| step1000 | 127 | 0.993 | 0.992 (0.824) |
| step8000 | 0 | 0.920 | 0.876 (0.605) |
| step36000 | 0 | 0.846 | 0.816 (0.571) |
| step72000 | 0 | 0.855 | 0.815 (0.501) |

- **step72000**, the only H6 checkpoint with a verified file, has all 192 matrices failing best-case (a). The smallest best-case KS is 3.91 times its threshold, and the median is 6.77.
- No optimum lies at the boundary of the search at any checkpoint, under the A11.0 definition (σ/σ̂ ≤ 0.251303) or at the upper end.
- **Scaling at step72000 (A9.7 (vi)).** The median bulk KS over its threshold is 13.5–26.6 by type, and the absolute median bulk KS is 0.042–0.086. That is the range of the counted 1B–12B models (A10.4).

### A12.5 Restart cosines (A9.11.2)

The median sketch cosine with step0 over the restart set (128 matrices) falls at every step:

| Checkpoint | Median cosine |
|---|---|
| step512 | 0.998 |
| step1000 | 0.993 |
| step36000 | 0.350 |
| step72000 | 0.249 |

- No checkpoint is a restart. The step-0 reference is the sketch of the sharded step-0 files (`ext_sketch_2.8b_step0.npz`).
- The embed_in cosine is reported descriptively: 0.988, 0.954, 0.321 and 0.241.

### A12.6 What this does not change

H6 stays supported and H7 stays failed (A10). 2.8B counts as not meeting either, under A9.3 and A9.10.3, whatever these records show.

## Amendment 13 — November 16, 2026

Everything above this line, including Amendments 1 to 12, is unchanged, except that this amendment revises the tie-break between the two strength families of A11.1. It is written after the S2 x̂ summaries were committed and before any control matrix was simulated. It changes no other rule, threshold, cutoff or verdict.

**What had been read when this was written.**
- Everything listed in Amendment 12.
- The three S2 x̂ summaries (`results/extension/a11_xhat_{160m,1b,12b}.json`, commit `7cef29f`), with the logs of Explorer job 11914071.
- No control matrix (A11.1) had been simulated. No A11.2 or A11.3 statistic had been computed.

### A13.1 What the summaries show

Every S2 strength lies above the BBP threshold: x̂/x_c > 1 for all values in all six shapes (minimum 1.001). This follows from the method. The BBP inversion is defined only for singular values above the MP edge λ₊, so it returns no strength below the threshold.

S2 therefore contains no sub-threshold spikes. Those are the spikes most likely to distort the bulk without producing outliers. S1 includes them: about a third of its strengths lie below x_c.

A11.1 let S2 decide if the families disagreed, on the grounds that S2 matches the real outliers. Read literally, that rule would let the family without sub-threshold spikes, and so likely the more lenient one, decide the claim.

### A13.2 Revised tie-break

If S1 and S2 disagree, the claim is scoped by the family whose controls fail more, which is the more conservative result. Both families are reported in full. This replaces the sentence in A11.1 beginning "If S1 and S2 disagree, S2 decides the scoped claim."

- **Overall.** The outcome taken is the more conservative of the two families' outcomes. From least to most conservative:
  - outcome 1 (the claim stands);
  - outcome 3 (intermediate);
  - outcome 2 (the claim is narrowed).
- **Cell by cell.** For an intermediate outcome, the label that scopes the claim in each cell is the more failing of the two families' labels. From least to most failing: "mostly pass", "intermediate", "mostly fail".
- **Implementation.** The code is `scripts/a11.py`, function `decide`, called by `control-summary`.

## Amendment 14 — November 20, 2026

Everything above this line, including Amendments 1 to 13, is unchanged. This amendment records the outcomes of the three analyses declared in Amendment 11, as A10 recorded H6 and H7. It changes no rule, threshold, count or hypothesis.

Only the A11.1 decision is a pre-declared outcome. The secondary best-case comparison (A11.1), the ECDF curves (A11.2) and the fixed-fraction statistic (A11.3) are descriptive and decide nothing. No earlier verdict changes: H1 to H3 stay withdrawn, H5 stays failed, H6 stays supported and H7 stays failed (A10, A12).

**What had been read when this was written.**
- Everything listed in Amendment 13.
- The 36 A11.1 control records (`results/extension/a11_control_cell{00..35}.json`, commit `e412b99`) with the logs of Explorer job 11914306 (`cb42dbb`), computed with code commit `b24d9bb`, whose analysis code is that of `ff317fd`.
- `a11_control_summary.json` (`062c4cd`), written by `a11.py control-summary` with the A13 decision.
- `a11_control_secondary.json` (`052d30a`), written by `a11.py control-secondary`.
- The eight A11.3 threshold files (`a11_ff_thresholds_<shape>.json`, `87f147a`) with the logs of Explorer job 11914307 (`5b128a8`), code commit `b24d9bb`.
- The A11.2 records `a11_ecdf_{160m,1b,12b}.json` and the A11.3 records `a11_ff_{160m,1b,1.4b,6.9b,12b}.json` (`5ba2a32`, `538b563`, `65738e8`, `175ff07`), with the logs of Explorer job 11983248 (`196b7aa`), all computed with code commit `052d30a`. The 160M records were computed on the Mac from the cached Stage 1 weights.
- Every record was checked before commit:
  - its cell, shape, rank, seed, thresholds and code commit, and every pass flag against its statistic;
  - each log's task, its exit status and, for the control, every logged replicate value against the record;
  - 51 control replicates re-simulated from their seeds, which matched every count and flag exactly, with relative differences in the statistics of at most 5 × 10⁻¹²;
  - for A11.2, the representative matrices and first failures against the committed records, and the curve maxima against the recorded bulk and best-case KS; for A11.3, the pass counts against the flags, and 16 160M statistics recomputed from the cached weights.

  No problem was found.

### A14.1 A11.1 outcome: outcome 2, the claim is narrowed

Gate (a) at σ̂ is the primary statistic. **All 3,600 control matrices fail it.** Every one of the 36 cells passes 0 of 100 (Wilson 95% interval 0.00 to 0.04), so every cell is "mostly fail":

| Shape | Rank r at p10, p50, p90 | S1: passing (a) | S2: passing (a) |
|---|---|---|---|
| 768 × 768 | 61, 100, 167 | 0, 0, 0 of 100 | 0, 0, 0 of 100 |
| 768 × 3072 | 44, 81, 98 | 0, 0, 0 | 0, 0, 0 |
| 2048 × 2048 | 86, 209, 272 | 0, 0, 0 | 0, 0, 0 |
| 2048 × 8192 | 84, 223, 270 | 0, 0, 0 | 0, 0, 0 |
| 5120 × 5120 | 338, 532, 717 | 0, 0, 0 | 0, 0, 0 |
| 5120 × 20480 | 456, 625, 758 | 0, 0, 0 | 0, 0, 0 |

- **S1:** outcome 2. All six shapes are "mostly fail" at the 50th-percentile r/m, against the four of six required.
- **S2:** outcome 2, for the same reason.
- **Decision (A13).** S1 and S2 agree, so the tie-break is not needed. Every cell's scoping label is "mostly fail". **The A11.1 outcome is 2.**
- **The claim this fixes.** Gate (a) cannot distinguish a non-MP background from high signal rank. The paper's claim is narrowed to "inconsistent with a low-rank spiked MP reference", and no claim is made about the background (A11.1).
- **Margins.** The controls do not fail narrowly. The median bulk KS over threshold per cell is 2.12 to 42.52, and the smallest single value among the 3,600 is 1.28.
- **Trained matrices.** All 1,056 trained matrices of these shapes at step72000 and step143000 fail gate (a), in every band.
- **Other gates.** The controls pass gate (b) in 96 to 100 of 100 per cell. No best-case optimum lies at the A11.0 boundary in any control.

### A14.2 Secondary: best-case (a), controls next to trained matrices

Best-case (a) is reported under the A11.1 labels, but it does not decide the claim. The trained matrices of each shape are banded by tertiles of their observed r/m, as in `a11_control_summary.json`. The values are best-case KS divided by the gate-(a) threshold.

| Shape, band | Trained: median (min) | Trained passing | S1: passing, label, median | S2: passing, label, median |
|---|---|---|---|---|
| 768², p10 | 3.78 (2.55) | 0 of 32 | 100, mostly pass, 0.44 | 100, mostly pass, 0.38 |
| 768², p50 | 4.27 (3.80) | 0 of 32 | 100, mostly pass, 0.59 | 100, mostly pass, 0.41 |
| 768², p90 | 4.55 (3.44) | 0 of 32 | 73, intermediate, 0.90 | 100, mostly pass, 0.53 |
| 768 × 3072, p10 | 3.66 (2.28) | 0 of 16 | 100, mostly pass, 0.61 | 92, mostly pass, 0.90 |
| 768 × 3072, p50 | 4.25 (2.64) | 0 of 16 | 80, mostly pass, 0.91 | 0, mostly fail, 1.37 |
| 768 × 3072, p90 | 4.67 (2.76) | 0 of 16 | 50, intermediate, 1.00 | 0, mostly fail, 1.58 |
| 2048², p10 | 5.58 (0.95) | 2 of 107 | 100, mostly pass, 0.45 | 100, mostly pass, 0.39 |
| 2048², p50 | 7.69 (4.83) | 0 of 107 | 96, mostly pass, 0.81 | 100, mostly pass, 0.57 |
| 2048², p90 | 8.58 (6.15) | 0 of 106 | 47, intermediate, 1.01 | 90, mostly pass, 0.81 |
| 2048 × 8192, p10 | 4.88 (3.24) | 0 of 54 | 74, intermediate, 0.92 | 0, mostly fail, 1.55 |
| 2048 × 8192, p50 | 4.97 (3.55) | 0 of 53 | 0, mostly fail, 2.01 | 0, mostly fail, 3.45 |
| 2048 × 8192, p90 | 6.12 (4.14) | 0 of 53 | 0, mostly fail, 2.39 | 0, mostly fail, 3.98 |
| 5120², p10 | 11.25 (8.25) | 0 of 96 | 39, intermediate, 1.03 | 100, mostly pass, 0.67 |
| 5120², p50 | 12.50 (9.15) | 0 of 96 | 0, mostly fail, 1.59 | 76, intermediate, 0.89 |
| 5120², p90 | 12.72 (11.24) | 0 of 96 | 0, mostly fail, 2.23 | 1, mostly fail, 1.38 |
| 5120 × 20480, p10 | 10.80 (8.35) | 0 of 48 | 0, mostly fail, 3.91 | 0, mostly fail, 6.90 |
| 5120 × 20480, p50 | 10.03 (8.30) | 0 of 48 | 0, mostly fail, 5.09 | 0, mostly fail, 9.05 |
| 5120 × 20480, p90 | 10.66 (10.13) | 0 of 48 | 0, mostly fail, 6.00 | 0, mostly fail, 10.51 |

- **Labels.** Under best-case (a), S1 has 6 cells "mostly pass", 5 "intermediate" and 7 "mostly fail". S2 has 8, 1 and 9.
- **Medians.** The trained median is above both control medians in every band. The smallest ratios of trained to control median are against S2: 1.01 to 1.56 at 5120 × 20480, and 1.44 and 1.54 at 2048 × 8192 p50 and p90.
- **Overlap.** The smallest trained value is below the largest S2 control value in four bands: 2048 × 8192 p50 and p90, and 5120 × 20480 p50 and p90. It is below no S1 control maximum in any band.
- **Trained matrices passing best-case (a).** Two, both Pythia-1B attention.dense layer 15, at step72000 and step143000 (A10.1).
- **Rank-matching caveat.** The controls' TW99 counts are 0.43–0.56 (S1) and 0.64–0.87 (S2) of the planted r/m, as the range of per-cell medians. The trained matrices are banded by observed counts, and the planted ranks were set from observed counts. A trained matrix in a band therefore likely carries more signal rank than the control in that band. This comparison cannot separate the two.

### A14.3 A11.2: signed ECDF − MP curves (descriptive)

The representative matrices (median bulk KS at step143000) and their first failing checkpoints are:

| Model | Q | K | V | attn. output | MLP up | MLP down |
|---|---|---|---|---|---|---|
| 160M | layer 6, step1000 | 7, step1000 | 5, step1000 | 4, step1000 | 6, step8000 | 8, step1000 |
| 1B | 9, step1000 | 9, step1000 | 13, step8000 | 5, step512 | 9, step1000 | 6, step512 |
| 12B | 31, step8000 | 5, step8000 | 14, step8000 | 2, step512 | 11, step8000 | 32, step512 |

The curves compare the ECDF of the gate-(a) bulk (values ≤ τ₉₉) with the MP law. Their largest absolute values agree with the recorded bulk and best-case KS to within the curves' 400-point grid. Locations are given as multiples of λ₊.

- **step0.** All 18 curves stay within ±0.005 at both scales, and the best-case σ/σ̂ is 0.998 to 1.001.
- **step143000, at σ̂.** In all 18, the bulk ECDF lies above MP at small λ and slightly below it near the upper edge:
  - largest positive difference +0.046 to +0.124, at 0.05 to 0.32 λ₊;
  - largest negative difference −0.006 to −0.024, at 0.77 to 0.94 λ₊;
  - excluded fraction r/m 0.084 to 0.188.

  Relative to MP at σ̂, the retained bulk has more mass at small λ and less near λ₊.
- **step143000, at the best-case σ.** The search lowers σ (σ/σ̂ 0.31 to 0.94) and excludes more values (r/m 0.130 to 0.576). The two differences become nearly equal in size and opposite in sign, ±0.017 to ±0.047, positive at 0.03 to 0.33 λ₊ and negative at 0.66 to 0.84 λ₊.
- **First failing checkpoint, at σ̂.** In 17 of 18, the pattern is the same as at step143000 but smaller: the largest positive difference is +0.002 to +0.100, at 0.16 to 0.52 λ₊. The exception is 160M V layer 5 at step1000, whose largest difference is negative (−0.010 at 0.77 λ₊). The excluded fraction is 0.003 to 0.132.
- **Scope.** These curves are of trained matrices only. No ECDF of a control matrix was computed, so A11.2 does not show whether the A11.1 controls fail gate (a) with the same pattern.

### A14.4 A11.3: fixed-retained-fraction statistic (descriptive)

No matrix passes at any retained fraction. Matrices passing, of all step72000 and step143000 matrices:

| Model | Matrices | f = 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | Smallest KS / threshold (matrix, f) |
|---|---|---|---|---|---|---|---|
| 160M | 144 | 0 | 0 | 0 | 0 | 0 | 1.55 (attn. output 11, step72000, f = 0.6) |
| 1B | 192 | 0 | 0 | 0 | 0 | 0 | 1.29 (attn. output 15, step143000, f = 0.9) |
| 1.4B | 288 | 0 | 0 | 0 | 0 | 0 | 2.10 (attn. output 20, step72000, f = 0.5) |
| 6.9B | 384 | 0 | 0 | 0 | 0 | 0 | 3.73 (V 2, step143000, f = 0.5) |
| 12B | 432 | 0 | 0 | 0 | 0 | 0 | 5.22 (V 2, step72000, f = 0.5) |

- **Per type.** Every per-type count is 0, in every model and at every f.
- **Size of the departure.** The median KS over threshold rises with f in every model: from 8.5 to 15.9 (160M), 12.4 to 28.7 (1B), 11.7 to 28.6 (1.4B), 11.5 to 51.3 (6.9B) and 13.3 to 66.6 (12B), at f = 0.5 and 0.9.
- **What fixing the membership shows.** A rank-defined bulk does not restore a fit, at the best σ on the A3.2 grid. It excludes from 10% of the spectrum, near the median TW99 fraction of the trained matrices, to 50%, about twice the largest.
- **Scope.** The thresholds come from Gaussian matrices with six spikes, as for gate (a). The statistic was not computed on the A11.1 controls. A11.3 therefore does not show whether a Gaussian background with high signal rank would pass it, and it cannot qualify the A11.1 decision.

### A14.5 What A11.4 requires restating in the paper

A11.4 requires the paper's claim about the regime failure to be restated according to A11.1 before the revised paper is posted. Under outcome 2, statements that the trained weights depart from an MP or MP-like *background* or *bulk* must be narrowed to "inconsistent with a low-rank spiked MP reference", with no claim about the background. The locations, in the current paper (`b24d9bb`):

1. **Abstract** (`main.tex`, lines 64–66): "Trained transformer weights fall outside that reference. All 504 late-training matrix–checkpoints … fail a bulk-fit gate even after optimizing the noise scale." It must name the reference as low-rank spiked MP and state the A11.1 result.
2. **Introduction**, paragraph 5 (`introduction.tex`, line 58): "the bulk departs from the MP reference early in training".
3. **Introduction**, contribution 3 (`introduction.tex`, line 96): "We document failure of the MP-like bulk reference across seeds, model sizes and two families".
4. **Results**, the heading of §5.2 (`results.tex`, line 76): "Trained weights of Pythia-70M to 410M leave the random-matrix regime early". Rank-matched Gaussian matrices are random matrices that also fail.
5. **Results**, §5.2, best-case paragraph (`results.tex`, line 103): "does not recover an MP-like bulk".
6. **Results**, Figure 5 caption (`results.tex`, line 155): "Most matrices leave the MP bulk by step 1000".
7. **Results**, scaling paragraph (`results.tex`, line 241): "rather than a larger departure from MP".
8. **Results**, end of §5.4 (`results.tex`, lines 318–320): "the failure of the MP-like bulk assumption is therefore not specific to one training run or one model family".
9. **Discussion**, paragraph 1 (`discussion.tex`, lines 4–12): the regime finding. It must say that gate (a) cannot distinguish a non-MP background from high signal rank (A11.1).
10. **Discussion**, paragraph 4 (`discussion.tex`, lines 40–46): "A non-MP spectrum can arise from structured noise or heavy tails". It presupposes a non-MP spectrum, and it omits high signal rank in a Gaussian background, which A11.1 shows is sufficient to fail gate (a).
11. **Limitations**, paragraph 2 (`limitations.tex`, lines 11–21): "which tilts the gate toward failure; the best-case scale search addresses only part of this". A11.1 has now tested this directly: rank-matched Gaussian controls fail gate (a) in every cell.

In addition, A11.4 ("every result is reported") requires:

12. **A report of A11.1 to A11.3** in Results, with the control described in Method; no section of the paper reports them yet.
13. **The amendment listing:** the appendix table (`appendix.tex`, after line 40) and Code and Data Availability (`main.tex`, lines 100–105, "Amendments 1–13").

These locations need no change, because they already refer to the calibrated or reference regime and not to the background:
- the teaser caption;
- `results.tex` lines 118 and 307 ("the reference regime");
- the Discussion's onset paragraph;
- `validation.tex` lines 141–144 ("point to the structure of the trained matrices"), which is consistent with high signal rank;
- the related-work statements on non-MP deformation models (`related_work.tex`, lines 62–66);
- the H6 rationale in Method (`method.tex`, lines 438–441), which states the pre-registered hypothesis as it was written.

### A14.6 What this does not change

H1 to H3 stay withdrawn, H5 stays failed, H6 stays supported and H7 stays failed (A10). The 2.8B record (A12) is unchanged. Gate (a) was a pre-registered condition for using the persistence null, and the trained weights still fail it; A11.1 changes what that failure can be taken to mean, not whether it occurred.

## Amendment 15 — November 20, 2026

Everything above this line, including Amendments 1 to 14, is unchanged. This amendment declares two descriptive analyses on the A11.1 control matrices before either is computed. They decide nothing. They change no rule, threshold, count, hypothesis or verdict, including the A11.1 decision (outcome 2, A14.1).

**Purpose.** A14.3 and A14.4 note that neither the ECDF curves (A11.2) nor the fixed-fraction statistic (A11.3) was computed on control matrices. Without them, the paper's ECDF figure cannot show whether rank-matched Gaussian matrices depart from MP in the same way as trained weights. This amendment lets that figure compare trained matrices with rank-matched controls.

**What had been read when this was written.**
- Everything listed in Amendment 14 (committed at `c833c91`).
- One development run, before this amendment was committed. While the code was being tested, cell 1 (768 × 768, p10, S2), replicates 0 and 1, was computed and its printed output was seen:
  - both replicates passed the identity check;
  - the largest absolute ECDF − MP difference at σ̂ was 0.0405 and 0.0480;
  - replicate 0 failed the fixed-fraction statistic at all five f, and replicate 1 passed at f = 0.5 and 0.6 and failed at 0.7, 0.8 and 0.9.

  The output file was deleted. These two replicates are recomputed in the declared run and reported with the others.
- The unit tests run the code on cell 0, replicate 0, and check only the structure of the output, not its values. No other ECDF curve or fixed-fraction statistic had been computed on any control matrix.

### A15.1 Matrices

- **Which matrices.** For each of the 36 A11.1 cells, the first 10 replicates (j = 0, …, 9) of that cell. That is 360 matrices in all, covering both families (S1 and S2) in every shape and r/m level.
- **How they are made.** Each matrix is re-simulated from its committed seed, `np.random.SeedSequence([11, c, j])`, with the A11.1 code. S2 strengths are resampled from the committed x̂ files.
- **Identity check.** Before any new statistic is used, the re-simulated matrix's gate-(a) bulk KS, best-case KS, optimal σ/σ̂, bulk size and TW99 count must agree with its committed record (`a11_control_cell<c>.json`). Integers and pass flags must match exactly, and the KS values and σ/σ̂ to a relative 10⁻⁶. A replicate that fails the check is reported and not used.

### A15.2 Analyses

1. **Signed ECDF − MP curves (as A11.2).**
   - For each matrix: the ECDF of the gate-(a) bulk (values ≤ τ₉₉) minus the MP law, at σ̂ and at that matrix's best-case σ (A3.2), with the A11.2 code.
   - **Per matrix, recorded:**
     - the largest positive and largest negative difference, and their locations as multiples of λ₊;
     - the largest absolute difference;
     - the excluded fraction r/m.
   - **Per cell:** the full curves of one representative replicate, the one with the median bulk KS of the 10, chosen as in A11.2.
2. **Fixed-retained-fraction statistic (as A11.3).**
   - For each matrix and f ∈ {0.5, 0.6, 0.7, 0.8, 0.9}: the A11.3 statistic, minimized over σ/σ̂ on the A3.2 grid.
   - Compared with the committed A11.3 thresholds of that shape (`a11_ff_thresholds_<shape>.json`).
   - Pass counts per cell and f.

### A15.3 Reporting

- Both analyses are descriptive and decide nothing. The A11.1 outcome stays 2 whatever they show.
- In the paper, these control curves may be shown next to the trained curves of the same shape and r/m band.
- The rank-matching caveat of A14.2 applies to every such comparison. Planted ranks were set from observed counts, and the controls' TW99 counts are 0.43–0.56 (S1) and 0.64–0.87 (S2) of the planted r/m.
- Ten replicates per cell describe typical curves. They do not estimate pass rates, which A11.1 already gives from 100 replicates.
- Every result is reported, whatever it is.

### A15.4 Implementation and order

- **Code.** `scripts/a11.py control-desc --cell c` writes `a11_control_desc_cell<c>.json`.
  - The 768 and 2048 cells (0–23) run on the Mac.
  - The 5120 cells (24–35) run on Explorer, with `scripts/slurm/a11_control_desc.sbatch`.
- **Order.**
  1. This amendment is committed, with the code and its tests.
  2. The runs follow.
  3. The records and logs are verified and committed before the paper uses them.

## Amendment 16 — November 20, 2026

Everything above this line, including Amendments 1 to 15, is unchanged. This amendment records the results of the two descriptive analyses declared in Amendment 15. Like A15, it decides nothing. It changes no rule, threshold, count, hypothesis or verdict, including the A11.1 decision (outcome 2, A14.1).

**What had been read when this was written.**
- Everything listed in Amendment 15 (committed at `c2ba73d`).
- The 36 A15 records `a11_control_desc_cell00.json` to `a11_control_desc_cell35.json` and their logs, committed at `c795b6b` (cells 0–23, Mac) and `2883be5` (cells 24–35, Explorer job 12021150), all from code `c2ba73d`.
- Cells 0, 1 and 13, re-computed on the Mac with the same code into a scratch folder (not committed), and compared with their records (A16.1).
- To place the trained matrices next to the controls, these committed records were re-read:
  - the A11.2 curves `a11_ecdf_{160m,1b,12b}.json` and the A11.3 statistics `a11_ff_{160m,1b,1.4b,12b}.json` (the models with A11.1 shapes; `a11_ff_6.9b.json` was not used);
  - the r/m bands in `a11_control_summary.json` (`062c4cd`), and, to assign each trained matrix of A16.4 to its band, its TW99 count from `results/stage1/summary_trajectory_160m.json` and `ext_{1b,1.4b,12b}_step{72000,143000}.json`, through `a11.trained_best_rows`.
- The two figures built from these records by `scripts/figures/ecdf.py` (`d08bb76`): `ecdf_trained_vs_control.pdf` (σ̂) and `ecdf_trained_vs_control_best.pdf` (best-case σ).
- No other record was computed or read for this amendment.

### A16.1 Identity check

- All 360 replicates passed the A15.1 identity check (240 of 240 on the Mac, 120 of 120 on Explorer). No replicate was dropped.
- Cells 0, 1 and 13 were run a second time on the Mac. Every value matched its record exactly.
- The development-run values disclosed in A15 (cell 1, replicates 0 and 1) were recomputed in the declared run and match: largest absolute difference at σ̂ 0.0405 and 0.0480; fixed-fraction results FFFFF and PPFFF.

### A16.2 Signed ECDF − MP at σ̂ (A15.2, item 1)

Controls: medians per cell over 10 replicates. Trained: the 18 A11.2 representative matrices at step143000, each placed in the r/m band that contains its observed r/m (as in Figure 1).

- **Positive excess.**
  - Controls: largest positive difference 0.015–0.093, located at 0.30–0.63 λ₊ (0.25–0.68 λ₊ over single replicates).
  - Trained: 0.046–0.124, located at 0.05–0.32 λ₊.
  - Location by shape, trained vs controls (single replicates):

    | shape | trained | controls |
    |---|---|---|
    | 768 × 768 | 0.05–0.08 | 0.25–0.51 |
    | 768 × 3072 | 0.19–0.20 | 0.50–0.68 |
    | 2048 × 2048 | 0.07–0.10 | 0.31–0.60 |
    | 2048 × 8192 | 0.26–0.31 | 0.51–0.66 |
    | 5120 × 5120 | 0.16–0.17 | 0.34–0.47 |
    | 5120 × 20480 | 0.27–0.32 | 0.53–0.61 |

    In every shape, the trained location is below the lowest control location.
- **Negative difference.**
  - Controls: −0.000 to −0.009 over single replicates. In 142 of 360 replicates it is smaller than 0.001 in magnitude. In the other 218 it lies at 0.87–1.00 λ₊, except for one 768 × 3072 replicate, at 0.12 λ₊.
  - Trained: −0.006 to −0.024, at 0.77–0.94 λ₊. The 12B values (−0.006 to −0.011) overlap the controls' range.
- **Excluded fraction.** Control medians are 0.022–0.139. The trained representatives are at 0.084–0.188. In all 18 panels, the trained value exceeds both control medians of its panel. This is the A14.2 rank-matching gap seen within the bulk: the controls exclude fewer values than the trained matrices whose bands they represent.

**A quantity not declared in A15.** The following ratio was not declared in A15. It is computed here from two quantities that A15.2 does record, the largest positive difference at σ̂ and the excluded fraction r/m, and, like the rest of this amendment, it decides nothing. The ratio of the first to the second is 0.56–0.76 for controls (single replicates) and 0.54–0.96 for the trained representatives (15 of 18 at 0.54–0.69; the other three are Pythia-160M attention output, MLP up and MLP down, at 0.86–0.96). The size of the positive excess at σ̂ therefore follows mostly from how much of the spectrum lies above τ₉₉. Its location is the clearer difference between trained and control matrices.

### A16.3 Signed ECDF − MP at best-case σ (A15.2, item 1)

- **Controls.** Largest absolute difference 0.001–0.018 (cell medians). The curves are balanced: medians of the largest positive difference are 0.001–0.018, and of the largest negative difference −0.001 to −0.018.
- **Trained.** 0.017–0.047, balanced as reported in A14.3.
- **Same panel.**
  - In 17 of 18 panels, the trained value exceeds the largest value in either control family (the maximum over the 20 replicates of the panel's S1 and S2 cells). The control maxima below are this per-panel maximum.
  - The exception is Pythia-12B mlp.dense_h_to_4h layer 11 (5120 × 20480, p90): 0.0178, against S2 maximum 0.0188 (S1 maximum 0.0112).
  - Square shapes: control maximum ≤ 0.0094, trained ≥ 0.0169.
  - MLP shapes: control maxima 0.0122–0.0188, trained 0.0178–0.0474.
- **Grid note.** The curves and the KS statistics are evaluated on different 400-point grids. The largest absolute curve difference therefore differs from the recorded KS. Over the 360 control replicates, the relative median and maximum differences are:
  - 0.4% and 3.9% at σ̂;
  - 2.2% and 31% at best-case σ, where values are small.

  Comparisons in this amendment and in Figure 1 use curve values only.

### A16.4 Fixed-retained-fraction statistic (A15.2, item 2)

- **Pass counts.**
  - Controls, out of 360: 115 at f = 0.5, 57 at 0.6, 10 at 0.7, and 0 at 0.8 and 0.9.
  - Trained: 0 of 1,056 matrices in the A11.1 shapes, at every f (A14.4).
- **Pass counts per band, f = 0.5, 0.6, 0.7, 0.8, 0.9.** Controls are out of 10 replicates. Trained counts are 0 at every f in every band.

  | shape | band | trained n | S1 | S2 |
  |---|---|---|---|---|
  | 768 × 768 | p10 | 32 | 10 10 7 0 0 | 9 8 0 0 0 |
  | | p50 | 32 | 9 6 0 0 0 | 10 4 0 0 0 |
  | | p90 | 32 | 8 0 0 0 0 | 1 0 0 0 0 |
  | 768 × 3072 | p10 | 16 | 10 8 2 0 0 | 9 4 0 0 0 |
  | | p50 | 16 | 6 0 0 0 0 | 3 0 0 0 0 |
  | | p90 | 16 | 2 0 0 0 0 | 0 0 0 0 0 |
  | 2048 × 2048 | p10 | 107 | 10 10 1 0 0 | 9 7 0 0 0 |
  | | p50 | 107 | 9 0 0 0 0 | 4 0 0 0 0 |
  | | p90 | 106 | 1 0 0 0 0 | 1 0 0 0 0 |
  | 2048 × 8192 | p10 | 54 | 3 0 0 0 0 | 1 0 0 0 0 |
  | | p50, p90 | 53, 53 | all 0 | all 0 |
  | 5120 × 5120 | all | 96 each | all 0 | all 0 |
  | 5120 × 20480 | all | 48 each | all 0 | all 0 |

  17 of the 36 control cells pass at no f: all 12 cells of the 5120 shapes, the four cells of 2048 × 8192 p50 and p90, and 768 × 3072 p90 S2.
- **KS / threshold, smallest over f, per matrix.**
  - Trained: per-band minima 1.29–33.23.
  - Controls: per-band maxima 0.88–6.52.
  - In every band, no trained matrix is at or below the largest control value of that band and family.

### A16.5 Reporting and caveats

- Both analyses are descriptive. The A11.1 outcome stays 2.
- The A14.2 rank-matching caveat applies to every comparison above. The controls' TW99 counts are 0.43–0.56 (S1) and 0.64–0.87 (S2) of the planted r/m. In every Figure 1 panel, the trained matrix excludes more of its spectrum than the controls do (A16.2).
- Ten replicates per cell describe typical behaviour and do not estimate pass rates (A15.3). Each trained curve is one representative matrix (A11.2).
- The fixed-fraction statistic fails in all control cells of the 5120 shapes and of 2048 × 8192 p50 and p90. In those shapes, trained failures at every f (A14.4) are therefore not specific to trained weights. In the other shapes, some controls pass at f ≤ 0.7, and no trained matrix does.
- **Paper use.** Figure 1 (`ecdf_trained_vs_control.pdf`) shows the σ̂ curves. The appendix figure `ecdf_trained_vs_control_best.pdf` shows the best-case curves. Each is built from the records above by `scripts/figures/ecdf.py`, and each caption states the rank-matching caveat.

## Amendment 17 — November 21, 2026

Everything above this line, including Amendments 1 to 16, is unchanged. This amendment declares one descriptive analysis, a control matched on the detected rather than the planted outlier count, before any part of it is run. It changes no rule, threshold, statistic, count, hypothesis or verdict, including the A11.1 decision (outcome 2, A14.1). H1 to H7 and every earlier decision are unchanged in every outcome below.

**What had been read when this was written.**
- Everything listed in Amendment 16 (committed at `0fb1408`), and the A16 results.
- An external reviewer's report on the paper, dated November 21, 2026, and the author's review packet of that date. The packet sets out every passage marked for review, with the committed records behind its numbers.
- The paper revisions of November 21, 2026, up to commit `d40aefe`. These computed no new statistic. They tabulated, from committed records only:
  - the A16 peak locations shape by shape (`paper/tables/ecdf_peaks.tex`);
  - the A16 fixed-fraction comparison band by band (`paper/tables/ff_bands.tex`);
  - the A11.3 fixed-fraction thresholds (`paper/tables/ff_thresholds.tex`);
  - the A5.4 draw-level H5 effects (`paper/tables/h5_draws.tex`).
- **A renormalization effect in the A11.2/A15 ECDF curves**, found by reading `scripts/a11.py` `ecdf_curves`:
  - The curves compare the bulk ECDF, renormalized over the values at or below τ₉₉, with the full MP CDF.
  - Removing r of m values multiplies the bulk ECDF by m/(m − r) below τ₉₉, so excluding more of the spectrum by itself raises the curves, including at small λ.
  - In every band the trained matrices have higher observed outlier counts than the A11.1 controls. So part of the A16.2 difference between trained and control curves may reflect this.
- The planted-to-detected ratios recorded in `a11_control_secondary.json`: 0.43–0.56 (S1) and 0.64–0.87 (S2), as ranges of per-cell medians.
- The runtimes recorded in the A11.1, A15 and extension records, read for the compute estimate.
- The targets of A17.2, computed from committed records for this amendment.
- No control matrix has been simulated and no trained matrix has been read for this amendment.

### A17.1 Question and motivation

In A16.2, each representative trained matrix's positive ECDF − MP excess peaks at smaller λ/λ₊ than every evaluated control replicate, in all six shapes. Two features of that comparison favour the trained matrices:
- In every band they have higher observed outlier counts than the controls.
- Through the renormalization effect above, a larger excluded fraction by itself raises the curves.

A17 asks whether the location difference survives when two things change:
- each control cell's planted rank is tuned so that its **detected** outlier fraction matches the trained matrices' observed fraction in its band;
- the trained side uses **every** trained matrix of the band rather than one representative.

### A17.2 Targets

For each shape s and band b, the target t(s, b) is the median observed r/m (τ₉₉ count / m at σ̂) of the trained matrices in that band:
- the bands are the tertiles of observed r/m in `a11_control_summary.json`;
- the matrices are those of `scripts/a11.py` `trained_rows`: Pythia-160M, 1B, 1.4B and 12B at step72000 and step143000.

These values were recomputed from the committed records for this amendment. The A17 code must reproduce them to four decimals.

| shape | p10 | p50 | p90 |
|---|---|---|---|
| 768 × 768 | 0.0853 | 0.1302 | 0.1895 |
| 768 × 3072 | 0.0677 | 0.1048 | 0.1257 |
| 2048 × 2048 | 0.0684 | 0.1016 | 0.1243 |
| 2048 × 8192 | 0.0559 | 0.1089 | 0.1289 |
| 5120 × 5120 | 0.0759 | 0.1037 | 0.1315 |
| 5120 × 20480 | 0.0973 | 0.1221 | 0.1459 |

### A17.3 Tuning procedure (36 cells: 6 shapes × 3 bands × 2 families)

Everything else is as in A11.1 and unchanged:
- the noise, Z with iid N(0, 1/n) entries;
- the Haar factors;
- the strength families: S1 log-uniform on [0.5, 4] x_c, and S2 resampled from the recorded x̂;
- the pipeline (`extension_stats.matrix_record`);
- the gate-(a) thresholds.

1. **Grid.** Planted fraction ρ_k = c_k · t(s, b), with c_k ∈ {1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00, 3.50}. The planted rank is r_k = round(ρ_k · m), capped at ⌊0.75 m⌋.
2. **Sweep.** 20 replicates per grid point, seeds `SeedSequence([17, 0, cell, k, j])`, j = 0, …, 19. For each replicate, record the detected fraction d = τ₉₉ count / m at σ̂. Let D_k be the median of d over the 20 replicates.
3. **Choice.** Let k\* be the grid point whose D_k is nearest t. Accept it if |D_k\* − t| ≤ 0.10 t.
4. **Otherwise, one interpolation.** Interpolate the planted rank linearly in D between the two grid points that bracket t, run 20 more replicates (`SeedSequence([17, 0, cell, 99, j])`), and accept if within the tolerance.
5. **Extension.** If D_k < t for every k, extend the grid once with c ∈ {4.00, 5.00} (k = 9, 10), still capped at ⌊0.75 m⌋, and apply steps 3–4.
6. **Stopping rule.** A cell still outside the tolerance is recorded as **unmatched**, reported, and given no further tuning.
7. **Confirmation.** 100 fresh replicates at the chosen rank, seeds `SeedSequence([17, 1, cell, j])`. The cell is matched if the median detected fraction of these 100 is within 0.10 t. Otherwise it is unmatched. Sweep replicates are never reused.

### A17.4 Trained side

For every trained matrix of the six shapes in `trained_rows` (Pythia-160M, 1B, 1.4B and 12B, step72000 and step143000; 1056 matrices), compute the A15.2 curve summary (`a11.curve_summary` of `a11.ecdf_curves`) at σ̂ and at that matrix's best-case scale. Each matrix is assigned to its band as in A17.2. This reads the weights again but changes no record.

### A17.5 Statistics

On the 100 confirmation replicates of each matched cell:
- detected fraction (median, 10th–90th percentile) and chosen planted rank;
- **primary:** the A15.2 curve summary at σ̂ and at the best-case scale: largest positive difference and its location (λ/λ₊), largest negative difference and its location, excluded fraction;
- **secondary:**
  - the same curves at the true noise scale (σ = 1 by construction);
  - gate (a) and best-case (a) pass counts with 95% Wilson intervals;
  - the A11.3 fixed-fraction statistic against the committed `a11_ff_thresholds_<shape>.json`.

For each band and scale, the peak locations of all trained matrices of the band.

### A17.6 Outcome rule (descriptive; per scale, σ̂ and best-case, reported side by side)

- **Counted band.** A band counts if both families' cells are matched.
- **Separated band.** The band is **separated** if the median peak location of its trained matrices is below the lowest peak location among its 200 matched control replicates (both families). Alongside it, report:
  - the fraction of the band's trained matrices whose peak lies below that control minimum;
  - the control 5th percentile.
- **Counted shape.** A shape counts if at least two of its three bands count.
- **Separated shape.** A counted shape is **separated** if every counted band of the shape is separated.
- **Outcome A (survives):** at least four shapes count, and every counted shape is separated.
- **Outcome B (does not survive):** at least four shapes count, and at most two counted shapes are separated.
- **Outcome C (mixed):** at least four shapes count, and neither A nor B holds. The result is reported shape by shape.
- **Undetermined:** fewer than four shapes count.

**Interpretation, fixed now.**
- **A:** the A16 peak-location difference is not explained by the difference in detected outlier counts, for these two strength families. The renormalization effect cannot account for it, because the excluded fractions are matched. It remains descriptive and specific to the controls examined; latent signal rank and the background's distribution remain unidentified.
- **B:** the A16 location difference is attributed to the mismatch in detected counts and the renormalization effect. The paper withdraws it as a feature distinguishing trained matrices from Gaussian controls.
- **C:** the paper reports which shapes separate and makes no general statement.
- **If the σ̂ and best-case outcomes differ,** both are reported, and the paper states the weaker one.
- **In every outcome:** H1 to H7, the A11.1 decision and every earlier decision are unchanged.

### A17.7 Records and code

- **Code:** `scripts/a17.py`, which imports the A11.1, A11.2, A11.3 and A15 functions of `scripts/a11.py` unchanged.
- **Records:** written to `results/extension/`, with refusal to overwrite.
  - `a17_sweep_cell<ii>.json`: every sweep replicate's planted rank and detected fraction, and the choice;
  - `a17_control_cell<ii>.json`: the confirmation replicates and their summaries;
  - `a17_trained_<model>.json`: curve summaries of every trained matrix;
  - `a17_summary.json`: targets, matched or unmatched status, per-band and per-shape separation, and the outcome for each scale.
- No existing record, threshold or script is modified.

### A17.8 Compute estimate

Per-replicate costs come from the recorded runtimes:
- A15 re-simulations, Mac, including ECDF and fixed-fraction statistics: about 1.1 s at 768 × 768 and 768 × 3072, 4.1 s at 2048 × 2048 and 9.5 s at 2048 × 8192;
- A15 on Explorer node c3148: about 50 s at 5120 × 5120 and 110 s at 5120 × 20480.

Each shape has 6 cells × (9 × 20 sweep + 100 confirmation) = 1,680 matrices, plus up to 6 × 60 for interpolation and extension.
- **Mac:** the four smaller shapes take about 7.4 h.
- **Explorer:** the two 5120 shapes take about 75 job-hours at 16 threads (about 1,200 core-hours), or about 9 h wall-clock with 12 concurrent cell jobs.
- **Trained side:** the recorded extension runs read and analysed the 1B, 1.4B and 12B checkpoints at step72000 and step143000 in about 9.4 job-hours on Explorer. Pythia-160M runs locally.

## Amendment 18 — November 21, 2026

Everything above this line, including Amendments 1 to 17, is unchanged. This amendment clarifies A17.4 and A17.8 before any A17 analysis is run. It changes no statistic, target, threshold, rule, outcome definition or verdict.

**What had been read when this was written.**
- Everything listed in Amendment 17 (committed at `dd31beb`).
- The A17 code and tests (`scripts/a17.py`, `tests/test_a17.py`, `scripts/slurm/a17_*.sbatch`; commit `2a62fc9`).
- A smoke test of that code, run in a scratch folder outside `results/` before this amendment. Its outputs were not committed and are not used:
  - cell 0's sweep with one replicate per grid point;
  - two confirmation replicates;
  - the Pythia-160M trained extraction. Of its output, only the six A11.2 representative matrices were compared with the committed `a11_ecdf_160m.json`, and they agreed exactly.
- No A17 record has been produced, and no A17.6 statistic or outcome has been computed.

### A18.1 Trained side (A17.4)

For Pythia-1B, 1.4B and 12B, the trained side reads the singular values stored in the extension's full records on Explorer (`ext_<model>_<step>_full.json`, step72000 and step143000). `scripts/extension_run.py` writes those records in the same run as the committed `ext_<model>_<step>.json`, so they hold the same values the committed extension records were computed from. Only Pythia-160M re-reads its cached weights. "Reads the weights again" in A17.4 applies to Pythia-160M alone.

### A18.2 Compute estimate (A17.8)

Because no checkpoint of 1B, 1.4B or 12B is downloaded or decomposed again, the 9.4 job-hour estimate for the trained side is conservative.

## Amendment 19 — November 24, 2026

Everything above this line, including Amendments 1 to 18, is unchanged. This amendment records the results of the A17 analysis and the outcome its rule decides (A17.6). It changes no rule, threshold, statistic, target, count, hypothesis or verdict. H1 to H7, the A11.1 decision (outcome 2, A14.1) and every earlier decision are unchanged.

**What had been read when this was written.**
- Everything listed in Amendment 18 (committed at `7fd78d7`).
- The A17 records, committed in this order: the trained side (`2660145`); the summary (`fc079be`); the sweep and confirmation records and logs of cells 0–23 (`729edbb`) and of cells 24–35 (`9d656fe`).
- An independent check of those records (`scripts/a17_verify.py`, `results/extension/a17_verify.json`; `a4e68aa`, extended with per-family control statistics at `a09de0f`). It rebuilds the targets, bands, tuning decisions, confirmation status, trained-side membership and A17.6 outcome from the raw records, without importing `scripts/a17.py` or `scripts/a11.py`.
- Nine replicates re-simulated on the Mac from their recorded seeds: cells 0 (twice), 4 (one sweep replicate), 5, 11, 13, 21, 24 and 35. All reproduce their records, including the two Explorer cells; bulk KS agrees to 10⁻¹⁴ relative at 5120 × 5120 and exactly elsewhere.

### A19.1 Runs

- **Mac** (code `2a62fc9`): sweeps and confirmations of cells 0–23, and the Pythia-160M trained side. **Explorer** (code `223fbc9`, which changes no code relative to `2a62fc9`): cells 24–35 (job 12053905) and the 1B, 1.4B and 12B trained side (job 12053906), every task exiting 0.
- The Mac sweep of cell 0 began about 10 s before the commit time of Amendment 18 (its record finished at 20:52:04 after 86.1 s; A18 is timestamped 20:50:48). All other runs started after it. A18 changed no part of the procedure.
- Cell 13's confirmation ran for 15.3 h of wall-clock time in a single uninterrupted process, against 0.1 to 0.2 h for the other confirmations of its shape; no partial record was resumed in any cell.
- No interpolation (A17.3 step 4) was needed: every matched cell was chosen at a grid point.
- The extension (step 5) ran in cells 4 and 5 (768 × 768, p90, S1 and S2), where all nine grid medians fell below t = 0.1895:
  - **Cell 4 (S1)** is **unmatched**. Its largest median detected fraction was 0.139, at c = 2.25, and detection fell at higher planted ranks. No grid point came within tolerance and none bracketed t, so no confirmation was run.
  - **Cell 5 (S2)** matched at c = 2.25 (rank 327). `scripts/a17.py` runs the extension before step 3 whenever every grid median is below t, whereas A17.3 lists step 3 first. In cell 5 both orders choose the same rank, because the grid point is within tolerance and no extension point is nearer t.
- The bands assign trained matrices by sorting on observed r/m, with ties at tertile boundaries broken as in `a11_control_summary.json`. Such ties occur at five boundaries, and breaking them in record order instead changes no band's separation and neither outcome.

### A19.2 Matching

35 of 36 cells are matched. Their confirmation medians lie within −7.9% and +5.7% of target; the cell-by-cell values are in `a17_verify.json`. No confirmation replicate passes gate (a) at σ̂ (0 of 3500).

Because cell 4 is unmatched, the 768 × 768 p90 band does not count. The shape still counts, with two bands, so all six shapes count at both scales.

### A19.3 Outcome (A17.6)

Peak location of the positive ECDF − MP excess, in units of λ₊. For each band: the median of the trained matrices (n = 16 to 107), the minimum and 5th percentile of the 200 matched control replicates, and the fraction of the band's trained matrices below the control minimum.

**At σ̂: outcome A.** All 6 counted shapes are separated, and so are all 17 counted bands.

| shape | band | trained median | control min | control p5 | trained below min |
|---|---|---|---|---|---|
| 768 × 768 | p10 | 0.064 | 0.259 | 0.295 | 0.94 |
| | p50 | 0.066 | 0.188 | 0.203 | 1.00 |
| | p90 | not counted (cell 4 unmatched) | | | |
| 768 × 3072 | p10 | 0.190 | 0.445 | 0.496 | 0.75 |
| | p50 | 0.180 | 0.465 | 0.485 | 1.00 |
| | p90 | 0.190 | 0.440 | 0.455 | 1.00 |
| 2048 × 2048 | p10 | 0.096 | 0.303 | 0.338 | 0.96 |
| | p50 | 0.091 | 0.253 | 0.278 | 1.00 |
| | p90 | 0.091 | 0.217 | 0.237 | 1.00 |
| 2048 × 8192 | p10 | 0.242 | 0.514 | 0.539 | 0.96 |
| | p50 | 0.282 | 0.489 | 0.504 | 1.00 |
| | p90 | 0.267 | 0.458 | 0.483 | 1.00 |
| 5120 × 5120 | p10 | 0.156 | 0.317 | 0.332 | 1.00 |
| | p50 | 0.161 | 0.262 | 0.287 | 1.00 |
| | p90 | 0.161 | 0.211 | 0.216 | 1.00 |
| 5120 × 20480 | p10 | 0.299 | 0.508 | 0.523 | 1.00 |
| | p50 | 0.327 | 0.482 | 0.497 | 1.00 |
| | p90 | 0.317 | 0.457 | 0.467 | 1.00 |

At σ̂ the fraction of trained matrices below the control 5th percentile equals the fraction below the control minimum in every band.

**At the best-case scale: outcome C.** Three of the 6 counted shapes are separated:
- **Separated:** 768 × 3072, 2048 × 8192 and 5120 × 20480 (the MLP shapes), in every band.
- **Not separated:** 768 × 768, 2048 × 2048 and 5120 × 5120 (the square shapes). Of their 8 counted bands, only 5120 × 5120 p10 is separated.

| shape | band | trained median | control min | control p5 | trained below min | trained below p5 |
|---|---|---|---|---|---|---|
| 768 × 768 | p10 | 0.051 | 0.005 | 0.040 | 0.00 | 0.28 |
| | p50 | 0.046 | 0.005 | 0.086 | 0.00 | 1.00 |
| | p90 | not counted | | | | |
| 768 × 3072 | p10 | 0.139 | 0.516 | 0.597 | 0.81 | 0.81 |
| | p50 | 0.126 | 0.536 | 0.586 | 1.00 | 1.00 |
| | p90 | 0.131 | 0.501 | 0.546 | 1.00 | 1.00 |
| 2048 × 2048 | p10 | 0.070 | 0.015 | 0.116 | 0.00 | 0.92 |
| | p50 | 0.051 | 0.000 | 0.000 | 0.00 | 0.00 |
| | p90 | 0.051 | 0.000 | 0.000 | 0.00 | 0.00 |
| 2048 × 8192 | p10 | 0.146 | 0.589 | 0.645 | 1.00 | 1.00 |
| | p50 | 0.161 | 0.564 | 0.609 | 1.00 | 1.00 |
| | p90 | 0.131 | 0.534 | 0.584 | 1.00 | 1.00 |
| 5120 × 5120 | p10 | 0.101 | 0.141 | 0.181 | 0.94 | 1.00 |
| | p50 | 0.101 | 0.000 | 0.000 | 0.00 | 0.00 |
| | p90 | 0.106 | 0.000 | 0.000 | 0.00 | 0.00 |
| 5120 × 20480 | p10 | 0.281 | 0.623 | 0.633 | 1.00 | 1.00 |
| | p50 | 0.332 | 0.588 | 0.603 | 1.00 | 1.00 |
| | p90 | 0.342 | 0.568 | 0.583 | 1.00 | 1.00 |

The fraction below the control 5th percentile is descriptive and is not part of the A17.6 rule. In the bands with a control 5th percentile of 0.000, at least 5% of the 200 control replicates have their best-case positive excess largest at λ = 0, the first grid point. No trained matrix does. In every square-shape band that is not separated, the control minimum comes from S2 replicates (`a17_verify.json`, per-family fields).

### A19.4 Decision

The σ̂ and best-case outcomes differ (A and C). Under A17.6 both are reported, and the paper states the weaker one, **outcome C**. The interpretation fixed for C applies: the paper reports which shapes separate and makes no general statement.

Concretely:
- **At σ̂**, the A16 peak-location difference persists in every counted shape and band against controls matched on the detected outlier count, so the excluded fractions are matched. The best-case result shows that the difference depends on the noise scale.
- **At the best-case scale**, the difference persists in the three MLP shapes and not in the three square shapes.
- The paper does not state that the trained excess peaks at smaller normalized eigenvalues than in every control, or that the location difference is explained or not explained by the difference in detected outlier counts.
- The result is specific to the two strength families. Latent signal rank and the background's distribution remain unidentified.

### A19.5 Unchanged

H1 to H7, the A11.1 decision (outcome 2), the A16 records and every earlier amendment are unchanged. Outcome C withdraws no earlier record. It replaces the A16 statement "in all six shapes" with the shape-by-shape result above, wherever the paper relies on the A16 location comparison as a general feature.

## Amendment 20 — November 24, 2026

Everything above this line, including Amendments 1 to 19, is unchanged. This amendment does three things:
- it records a correction to how the threshold intervals are described (A20.1);
- it records the H5 status after the A4.5 date (A20.2);
- it declares three descriptive analyses of existing A17 records, before any of them is computed (A20.3).

It changes no rule, threshold, statistic, target, count, hypothesis or verdict. **The A17 outcomes stand under the registered rule (A17.6), whatever the analyses of A20.3 show: σ̂ A, best-case C, with the paper stating C (A19.4).** H1 to H7, the A11.1 decision and every earlier decision are unchanged.

**What had been read when this was written.**
- Everything listed in Amendment 19 (`63f00b6`).
- The records committed since:
  - `a17_verify.json` with per-family fields (`a09de0f`);
  - `a17_curves.json` (`efe2e14`): full curves of the 35 representative confirmation replicates, re-simulated from their seeds and identical to their records;
  - `results/synthetic/threshold_ci_coverage.json` (`ad438ff`).
- A third external review of the paper (November 24, 2026), through the author's list of the points it raises.
- The code of `a11.ecdf_curves` and `a11.curve_summary`, read for A20.3(i).
- The paper revisions up to the commit that adds this amendment.
- No statistic declared in A20.3 has been computed.

### A20.1 Correction: the threshold intervals are not 95% intervals

The regime-gate thresholds and the fixed-fraction thresholds (A11.3) were reported with "95% confidence intervals from order statistics". The code (`derive_regime_thresholds.quantile_ci`, also used by `a11.py`) works as follows:
- It returns the order statistics X₍ₐ₎ and X₍ᵦ₎ of the n simulated values, with a = binom.ppf(0.025, n, 0.99) and b = binom.ppf(0.975, n, 0.99) + 1, and the upper index capped at n.
- For a continuous statistic, the number of simulated values below the true 99th percentile is Binomial(n, 0.99), so the interval's coverage is exactly P(a ≤ B ≤ b − 1), whatever the distribution.

The actual coverage (`threshold_ci_coverage.json`):
- **n = 1000** (every gate threshold; fixed-fraction thresholds with m ≤ 2048): X₍₉₈₃₎ to X₍₉₉₇₎, coverage **97.6%**.
- **n = 200** (fixed-fraction thresholds with m = 4096 and 5120): X₍₁₉₅₎ to the sample maximum, coverage **85.0%**. No distribution-free interval for the 99th percentile from 200 values can reach 95%, because all 200 lie below it with probability 0.99²⁰⁰ ≈ 0.134.

Wherever earlier amendments and records call these intervals 95% intervals, they are to be read as the order-statistic intervals with the coverage above.

**No decision used them.** The only rule that depends on a threshold interval is the undecided rule for shapes that used the A9.2 500-simulation fallback, and no shape used it (`h6_h7.json` → `fallback_shapes` is empty). The paper now states the computed intervals and their coverage, in Tables 4 and 5 and Method (`0a7a862`).

### A20.2 H5 after November 22, 2026

Under A4.5, the H5 decision remained pending until 410M was evaluated or until November 22, 2026. That date has passed, and 410M was not evaluated (`results/h5/analysis_160m.json` → `done_410m` is null). The rule therefore decides on 70M and 160M, with both required. 70M's trained result is withheld (step-0 check failed) and 160M falls short (24 of 72 flagged, 36 required), so **H5 fails under the registered rule**.

Separately, A5 (written after the outcome) had already made the verdict immediate by restricting the decision to 70M and 160M (A5.2, A5.5). Its role is unchanged, and the paper states the two separately.

### A20.3 Descriptive analyses declared (existing records only)

These analyses read only committed records: `a17_control_cell<ii>.json`, `a17_trained_<model>.json`, `a17_curves.json` and `a17_summary.json`. They simulate nothing, read no weights, and do not enter the A17.6 rule.

**(i) Peak amplitude, ties and non-positive excess.**
- **Amplitude alongside location.** For each counted band and each scale (σ̂ and best-case), report the peak amplitude (`max_pos`, the largest signed ECDF − MP difference) alongside its location (`max_pos_at`). For the band's trained matrices and for each family's 100 control replicates, give the median and the 10th–90th percentiles of both.
- **How the code handles these cases** (read from the code, not computed):
  - The location is `x[nanargmax(bulk)] / λ₊` on the 400-point grid from 0 to max(1.25 λ₊, min(λ_max, 2 τ₉₉)).
  - `nanargmax` returns the first maximum, so ties go to the smallest λ.
  - The first grid point is λ = 0, where the bulk ECDF and the MP CDF are both 0, so the curve is exactly 0 there.
  - The largest value is therefore never negative, and a curve with no strictly positive value reports amplitude 0 at location 0.
- **Counts.** Count the control replicates, and separately the trained matrices, per band and scale with:
  - `max_pos` = 0;
  - `max_pos` ≤ ε, with **ε = 0.001** fixed here, below the smallest gate-(a) KS threshold (0.00150);
  - location exactly 0.
- **Without those curves.** Report each band's control minimum, 5th percentile and separation again with the replicates of `max_pos` ≤ ε excluded. This is descriptive only, and the A17.6 outcome does not change.
- **Finer grid: not computable from stored records.** The curves are stored only on the 400-point grid, and only for the 35 representative replicates (`a17_curves.json`) and the 18 A11.2 trained representatives. The other replicates keep summaries only, and their singular values are not stored. A finer location would require regenerating spectra from the recorded seeds, which A20 does not do.

**(ii) Matching at both scales.** Per band, for the trained matrices and for each family's control replicates, at σ̂ and at the best-case scale (where the bulk is re-selected), report the median and 10th–90th percentiles of:
- the excluded fraction, `excluded_fraction` (the observed outlier count over m);
- the retained fraction, one minus the excluded fraction.

Also report the difference between the trained median and each family's median at each scale, and whether the 10% A17.3 tolerance on the median would hold at the best-case scale. That check is descriptive; A17 matched at σ̂ only.

**(iii) Controls at the true noise scale.** The confirmation records hold each replicate's curve summary at σ = 1 (`curves.true_sigma`). Per band and family, report the location and amplitude of the peak, and the excluded fraction, at the true σ alongside σ̂ and best-case. Also report the band comparison of A17.6 with the controls at the true σ and the trained matrices at σ̂ and at best-case. Trained matrices have no known noise scale, so the comparison separates the effect of estimating σ̂ on the controls from the deformation itself. It does not decide anything.

### A20.4 Records and code

- **Code:** `scripts/a20.py`, which reads the records above and computes only the quantities of A20.3, with tests.
- **Record:** `results/extension/a20_descriptive.json`, written with refusal to overwrite.
- **Results:** recorded in Amendment 21. Results 4.2 and Limitations will be updated from that record.
- No existing record, threshold or script is modified.

## Amendment 21 — November 24, 2026

Everything above this line, including Amendments 1 to 20, is unchanged. This amendment records the results of the descriptive checks declared in A20.3. It changes no rule, threshold, statistic, target, count, hypothesis or verdict. **The A17 outcomes stand under the registered rule (A17.6): σ̂ A, best-case C, with the paper stating C (A19.4).** H1 to H7, the A11.1 decision and every earlier decision are unchanged.

**What had been read when this was written.**
- Everything listed in Amendment 20 (`d7e2620`).
- `scripts/a20.py`, `tests/test_a20.py` and `results/extension/a20_descriptive.json` (`c314ce3`).
  - The record reproduces `a17_summary.json` in every band at σ̂ and at the best-case scale (`checks` is empty).
  - A separate recount, with band membership built by `scripts/a17_verify.py` rather than `a17.py`, agreed in all 68 band–family–scale groups.
- The paper revisions up to the commit that adds this amendment.

### A21.1 Peak amplitude and non-positive excess (A20.3(i))

The counts below cover the 17 counted bands (3400 control replicates and 1024 trained matrices per scale).

- **At σ̂:** no control replicate and no trained matrix has a largest positive difference at or below ε = 0.001. Trained and control amplitudes are of similar size: trained band medians 0.042–0.115, against family medians of 0.037–0.088.
- **At the best-case scale:**
  - **Controls:** 311 of the 3400 control replicates have `max_pos` ≤ 0.001, and all of them are S2 replicates in square shapes. Per band, out of 100 S2 replicates each:

    | shape | p10 | p50 | p90 |
    |---|---|---|---|
    | 768 × 768 | 0 | 3 | not counted |
    | 2048 × 2048 | 10 | 50 | 66 |
    | 5120 × 5120 | 45 | 58 | 79 |

  - **No positive excess at all:** 156 of the 311 (2048 × 2048 p50 19, p90 47; 5120 × 5120 p50 22, p90 68). As A20 stated from the code, their peak is located at λ = 0. Every location of exactly 0 belongs to a replicate with amplitude 0.
  - **No S1 replicate and no trained matrix** has `max_pos` ≤ 0.001.
  - **Amplitudes:** trained band medians are 0.017–0.047, against family medians of 0.000–0.024.
- **With the 311 replicates excluded (best-case, descriptive):** 5120 × 5120 separates in all three bands, with 94%, 98% and 99% of trained matrices below the control minimum. 768 × 768 and 2048 × 2048 still do not separate: their control minima of 0.005–0.051 come from S2 replicates with a small positive excess (0.0012–0.0032). Four of the six shapes separate under this exclusion; the outcome category would still be C.
- **Finer grid:** not computable from the stored records (A20.3(i)).

### A21.2 Matching at both scales (A20.3(ii))

- **At σ̂:** both families' median excluded fractions lie within 10% of the trained median in all 34 family–bands (relative differences −7.9% to +5.7%, the A17 confirmation range, since the excluded fraction at σ̂ is the detected fraction).
- **At the best-case scale:** the controls' median excluded fraction is below the trained median in every family–band, by 3% to 54% of it. It is within 10% in only 4 of the 34:
  - 2048 × 8192 p50, S2;
  - 5120 × 5120 p90, S1 and S2;
  - 5120 × 20480 p50, S2.
- The largest gaps are in the square shapes, for example 768 × 768 p50 (trained 0.401, S1 0.201, S2 0.186).
- The A17 matching therefore holds at the scale where it was done (σ̂), but not after the best-case optimization re-selects the bulk.

### A21.3 Controls at the true noise scale (A20.3(iii))

- At σ = 1, no control replicate has `max_pos` ≤ 0.001.
- Against the 200 control replicates of each band at the true scale, the median trained peak location is below the control minimum in all 17 counted bands:
  - with the trained matrices at σ̂, 75%–100% of them lie below that minimum;
  - with the trained matrices at their best-case scale, 81%–100% do.
- Descriptively, all six shapes separate under both comparisons.
- **Not like-for-like.** The controls' true σ is known, while the trained matrices' is not. Comparing controls at the true σ with trained matrices at σ̂ or at the best-case scale therefore does not compare like with like, and these results are reported as suggestive only.
- **S1:** the median peak location at the true scale lies between the σ̂ and best-case medians in every square-shape band, and near the best-case median in the rectangular shapes. For example, 2048 × 2048 p50 gives 0.293 (true), 0.308 (σ̂) and 0.210 (best-case).
- **S2:** in the square shapes, the median at the true scale lies above the σ̂ median. Its best-case median moves in both directions, falling to 0.005 and 0.000 in 2048 × 2048 p90 and 5120 × 5120 p90.

### A21.4 Reading (descriptive)

The best-case non-separation in the square shapes involves two features of the best-case comparison:
- fitting each control's own scale, under which the positive excess of many S2 replicates nearly or entirely vanishes;
- excluded fractions that are no longer matched after the bulk is re-selected.

Neither feature affects the σ̂ comparison. Against the controls at their true scale every counted band separates, which is suggestive only (A21.3).

None of this changes A17.6, and the paper continues to state the weaker outcome, C. Latent signal rank and the background's distribution remain unidentified, and the results are specific to the two strength families.

### A21.5 Paper

Results 4.2 and Limitations report A21.1–A21.3 briefly, with the true-σ caveat of A21.3, and the appendix reports them in detail, all from `a20_descriptive.json`; the numbers are checked by the manifest (`5b03aa0`). The outcome the paper states remains C.

## Amendment 22 — December 3, 2026

Everything above this line, including Amendments 1 to 21, is unchanged. This amendment corrects how three earlier amendments describe documents they list as read, records which of those documents were archived, and fixes the terms in which outcomes are reported. It changes no rule, threshold, statistic, target, count, hypothesis or verdict. H1 to H7, the A11.1 decision, the A17 outcomes and every earlier decision are unchanged.

**What had been read when this was written.**
- Everything listed in Amendment 21 (`ce1bf8d`), and the paper as released at `v1.0` (`7ef3cb2`).
- A review of `v1.0` by the study's faculty sponsor, received December 3, 2026. This one is a human review. It asks, among other things, who or what produced the documents the amendments call referee reports and external reviews, and that H6 and H5 be reported in the terms of A22.3.
- No statistic has been computed for this amendment, and no weight or results file was read beyond those already cited in the paper.

### A22.1 Provenance of the critiques

- The "two referee reports on the paper" (A11), the "external reviewer's report on the paper, dated November 21, 2026" (A17) and the "third external review of the paper (November 24, 2026)" (A20) were **AI-generated critiques produced by the author with ChatGPT and Claude, not human peer reviews**. No human reviewer was involved in any of them.
- There were four critiques across three dates: two read for A11 (November 14), one for A17 (November 21) and one for A20 (November 24). The critique A20 calls the "third" was therefore the fourth.
- Both ChatGPT and Claude were used across the four critiques. Which tool produced which critique was not recorded and cannot now be determined, so no single critique is attributed to either tool.
- Wherever Amendments 11, 17 and 20 say "referee report", "external reviewer's report" or "external review", read "AI-generated critique".
- Their role is unchanged: they were inputs the author read before writing those amendments, as each amendment states. None of them computed or supplied a statistic.

### A22.2 Archive status

- **November 14** (the two critiques read for A11): not archived.
- **November 21** (the critique read for A17): archived. It is committed with this amendment, verbatim, at `docs/ai_critiques/2026-11-21.md` (SHA-256 `26976498402bcfd8a28b9362e843a6f18763352c655dde022dd2295e2b340cb1`).
- **November 24** (the critique read for A20): not archived. The file meant to hold it contains only the shell command that was meant to paste it.
- For the two dates without an archive, the record of what the critiques raised survives only where the amendments themselves state it: A11 ("They raise the question that A11.1 tests…") and A20 ("through the author's list of the points it raises").

### A22.3 Reporting terms

- **H6** is reported as "met under the amended integrity rule" (A9.10.2), with the result under the original rule alongside it (at most 3 of 5). Where A10, A11 and later amendments say H6 is "supported", read it that way.
- **H5 and H7** are reported as "did not meet the registered criterion". Where earlier amendments say they "fail" or "failed", read it that way.
- **The H5 bootstrap** is described as testing the realized intervention draws: it resamples evaluation windows with each unit's draws held fixed, so it does not test bulk randomization as a kind of intervention.
- **The A15 fixed-fraction comparison** (A11.3) stays a descriptive analysis, declared before it was computed. Reporting it as a main result of the paper changes its prominence, not its status.

### A22.4 Paper

The paper's references to these documents, and its statement of AI use, are revised to match A22.1, and its verdict wording to match A22.3. No number in the paper changes because of this amendment.

## Amendment 23 — December 3, 2026

Everything above this line, including Amendments 1 to 22, is unchanged. This amendment records the timing of the first A17 run relative to Amendment 18. It changes no rule, threshold, statistic, target, count, hypothesis, outcome or verdict.

**What had been read when this was written.**
- Everything listed in Amendment 22 (`16d414a`).
- An audit of the branch `v1.1-revision` at `72177fc`, run on December 3, 2026 with Claude (an AI-generated audit, not a human review), which compared the start time of every committed A17 record with the commit time of Amendment 18.
- No statistic has been computed for this amendment, and no weight or results file was read beyond the timestamps and logs already committed.

### A23.1 The first A17 control sweep began before A18 was committed

- Amendment 18 (`7fd78d7`) is timestamped 2026-11-21 20:50:48 −0500 and says it was written "before any A17 analysis is run".
- The Mac sweep of control cell 0 (`results/extension/a17_sweep_cell00.json`, log `results/extension/cluster_logs/a17_mac/a17_cell00.log`) finished at 20:52:04 after 86.1 s, so it began at about 20:50:38, **about 10 s before A18 was committed**. Amendment 19 already records this.
- A18 changed nothing in the A17 procedure. It clarified only where the trained side reads its singular values (A18.1) and the compute estimate (A18.2). The control sweeps, confirmations, targets, tolerance and outcome rule are those of A17 (`dd31beb`), committed before any A17 run.
- The trained-side runs that A18.1 governs began afterward: the Explorer runs for Pythia-1B, 1.4B and 12B log their first timestamps at 20:51:57, 20:51:58 and 20:52:01 (`results/extension/cluster_logs/rmt-a17-trained-12053906_{0,1,2}.out`). The Pythia-160M trained extraction on the Mac logs no timestamps; Amendment 19 records it as starting after A18.
- No A17 record was written before A18 was committed: the first, `a17_sweep_cell00.json`, was written at 20:52:04.

### A23.2 Paper

The paper states that A18 was committed seconds after the first control sweep began and that it changed no part of the procedure. The A17 outcomes (A at σ̂, C at the best-case scale; the paper states C) are unchanged.

## Amendment 24 — December 3, 2026

Everything above this line, including Amendments 1 to 23, is unchanged. This amendment records that a smoke test ran before Amendment 18 was committed, whether any of its output is used, and how the recorded Pythia-160M trained-side run can be dated. It changes no rule, threshold, statistic, target, count, hypothesis, outcome or verdict.

**What had been read when this was written.**
- Everything listed in Amendment 23 (`b09f0c1`).
- A second audit of the branch `v1.1-revision` at `28676d4`, run on December 3, 2026 with Claude (an AI-generated audit, not a human review). It compared A18's own list of what had been read with the paper's statements about A18's timing.
- The committed A17 records, logs and code, and the files and file times in the Mac output folder that the A17 logs name (`rmt-a17-out`).
- No statistic has been computed for this amendment, and no weight or results file was read beyond those already cited in the paper.

### A24.1 A smoke test ran before A18 was committed

- Amendment 18 (`7fd78d7`, 2026-11-21 20:50:48 −0500) lists among what had been read "A smoke test of that code, run in a scratch folder outside `results/` before this amendment": cell 0's sweep with one replicate per grid point, two confirmation replicates, and the Pythia-160M trained extraction.
- A control sweep and the Pythia-160M trained-side extraction therefore ran before A18 was committed. A23's "first A17 control sweep" and its statement that the trained-side runs began after A18 refer to the **recorded** runs, whose records are committed.

### A24.2 No smoke-test output is used in any reported result

- Every Mac A17 log (25 files in `results/extension/cluster_logs/a17_mac/`) names the output folder `rmt-a17-out`, not a scratch folder. All 48 committed Mac A17 records (the sweeps and confirmations of cells 0–23 and `a17_trained_160m.json`) are byte-identical to the files of the same names in that folder.
- The committed sweep of cell 0 has 20 replicates at each of its 9 grid points, and its confirmation 100 replicates, against one per grid point and two in the smoke test. The Explorer records were written by jobs that started after A18: cells 24–35 between 20:51:58 and 20:58:28 (`cluster_logs/rmt-a17-control-12053905_{24..35}.out`), and the 1B, 1.4B and 12B trained side at 20:51:57, 20:51:58 and 20:52:01 (A23.1).
- `a17_summary.json`, `a17_verify.json`, `a17_curves.json` and `a20_descriptive.json` are computed from the committed records (A19, A20, A21).
- The only use of smoke-test output recorded anywhere is A18's own check that its six A11.2 representative matrices agreed exactly with the committed `a11_ecdf_160m.json`. That check enters no reported number.
- The smoke-test outputs were not committed, and no copy of them was found on the Mac.

### A24.3 Dating the recorded Pythia-160M trained-side run

- The committed log `a17_mac/a17_trained_160m.log` has no timestamps. The record's `code_commit` (`2a62fc9`) is that of the Mac checkout used for every Mac A17 record, from 2026-11-21 20:52 to 2026-11-22 20:30, so it does not date the run.
- The start of the run can be dated only from a file outside the repository. The Mac output `rmt-a17-out/a17_trained_160m.json`, byte-identical to the committed record, has modification time 2026-11-22 20:31:36 −0500; with the record's `runtime_s` of 78.8 s, the run began at about 20:30:17 on November 22, after A18. That file time is not committed and cannot be checked from the repository.

### A24.4 Paper

The paper states that A18 was committed about 10 s after the first recorded control sweep began, changed nothing in the procedure, and preceded every recorded trained-side run, citing this amendment. No number in the paper changes because of this amendment.

## Amendment 25 — December 3, 2026

Everything above this line, including Amendments 1 to 24, is unchanged. This amendment corrects one count stated in Amendment 24. It changes no rule, threshold, statistic, target, hypothesis, outcome or verdict.

**What had been read when this was written.**
- Everything listed in Amendment 24 (`6ef503a`).
- A third audit of the branch `v1.1-revision` at `c7a845e`, run on December 3, 2026 with Claude (an AI-generated audit, not a human review). It counted the committed Mac A17 records that A24.2 lists.
- The committed A17 records, and the files of the same names in the Mac output folder `rmt-a17-out`.
- No statistic has been computed for this amendment, and no weight or results file was read beyond those already cited in the paper.

### A25.1 Correction to A24.2

- A24.2 states: "All 48 committed Mac A17 records (the sweeps and confirmations of cells 0–23 and `a17_trained_160m.json`) are byte-identical to the files of the same names in that folder."
- The list it gives has **49** files: 24 sweeps (`a17_sweep_cell00.json` to `a17_sweep_cell23.json`), 24 confirmations (`a17_control_cell00.json` to `a17_control_cell23.json`) and the Pythia-160M trained record (`a17_trained_160m.json`). All 49 have `code_commit` `2a62fc9`. Forty-eight record the host of the Mac; `a17_control_cell04.json`, the record of the unmatched cell, records no host, and its log, `a17_mac/a17_cell04.log`, is a Mac log.
- All 49 are byte-identical to the files of the same names in `rmt-a17-out` (compared with `cmp` on December 3, 2026). That folder is outside the repository, so the comparison cannot be checked from the repository.
- "48" in A24.2 is a counting error. Every other statement of A24 is unchanged.

### A25.2 Paper

The paper does not state this count. No number, statement or verdict in the paper changes because of this amendment; the amendment count and the amendments table are updated.

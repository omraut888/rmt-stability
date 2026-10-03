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

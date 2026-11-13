"""Per-matrix statistics of the Amendment 9 extension, as the A9.4 format check computed them.

matrix_record returns exactly the fields and values of format_check.matrix_record:
  bulk_ks          bulk KS at median sigma_hat              derive_regime_thresholds.bulk_ks
  best_ks, sigma_ratio, n_bulk, r_at_best
                   the A3.2 best-case fit                   robustness_best_mp_fit.best_mp_fit
  bulk_ipr         bulk IPR                                 derive_regime_thresholds.bulk_ipr
  r_tw99           TW99 outlier count                       stage1_gate_and_regime.spectrum
  excess_kurtosis  entry excess kurtosis                    scipy.stats.kurtosis(axis=None)
  pass_a, pass_a_best, pass_b, sigma_ratio_at_grid_edge
It calls the same functions, but computes the singular values once
(np.linalg.svd(Y, compute_uv=False)) and passes them to bulk_ks, best_mp_fit and
spectrum, instead of letting each repeat the same decomposition. bulk_ipr needs
the singular vectors and runs its own full SVD, as before. Two SVDs per matrix
instead of five; tests/test_extension_stats.py checks the result equals
format_check.matrix_record exactly.

With step0=True it adds the A9.3 statistics of step0_extension.step0_stats
(full-spectrum KS, the count above TW99, KS / (a) threshold), from the same
singular values.
"""
import numpy as np
from scipy.stats import kurtosis

from derive_regime_thresholds import _normalised_sq_sv, bulk_ipr, bulk_ks
from rmt.mp import ks_vs_mp
from rmt.spiked import tw_edge_threshold
from robustness_best_mp_fit import GRID, best_mp_fit
from stage1_gate_and_regime import GATE_KS, spectrum


def matrix_record(Y, th, step0=False):
    """(record, singular values) for one oriented float64 matrix and its shape's thresholds."""
    m, n = Y.shape
    s = np.linalg.svd(Y, compute_uv=False)
    best, ratio, n_bulk, r_best = best_mp_fit(Y, s)
    cell = dict(bulk_ks=bulk_ks(Y, s), best_ks=best, sigma_ratio=ratio, n_bulk=n_bulk, r_at_best=r_best,
                bulk_ipr=bulk_ipr(Y), r_tw99=spectrum(Y, s)[2], excess_kurtosis=float(kurtosis(Y, axis=None)),
                ks_threshold=th["ks_q99"], ipr_threshold=th["ipr_q99"])
    cell.update(pass_a=bool(cell["bulk_ks"] <= th["ks_q99"]), pass_a_best=bool(best <= th["ks_q99"]),
                pass_b=bool(cell["bulk_ipr"] <= th["ipr_q99"]),
                sigma_ratio_at_grid_edge=bool(ratio <= GRID[0] or ratio >= GRID[-1]))
    if step0:  # as step0_extension.step0_stats
        lam = _normalised_sq_sv(s, m, n)
        ks = ks_vs_mp(lam, m / n)
        cell.update(a93_ks=ks, a93_n_above_tw99=int(np.sum(lam > tw_edge_threshold(m, n, 0.99))),
                    a93_ks_over_a=ks / th["ks_q99"], a93_ks_pass=bool(ks < GATE_KS))
    return cell, s

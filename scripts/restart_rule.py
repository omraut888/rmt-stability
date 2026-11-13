"""The restart rule: A9.7 (v), the matrix set of A9.9, the definition of A9.11.2.

The median is a median sketch cosine with the matrix's own step0, taken over the
restart matrices: Q, K, V and mlp.dense_h_to_4h in every layer (A9.9: the literal
reading of "all types except attention.dense and mlp.dense_4h_to_h"). embed_in is
excluded from the median; its cosine is reported descriptively. Cosines come from
the step-0 sketches saved by step0_extension.py, at the positions of
step0_extension.sketch_positions.

A9.11.2: a checkpoint used by H6 (step72000, step143000) or H7 (step1000) is a
restart if (i) its median exceeds RESTART_COSINE (0.9) and (ii) that median exceeds
the median of the previous analysed checkpoint of the same model (PREVIOUS: step512
for step1000, step36000 for step72000, step72000 for step143000) by more than JUMP
(0.05). Both comparisons are strict. The rise in (ii) is rounded to 12 decimals
before the comparison, so that a rise of exactly 0.05 in decimal terms (e.g. 0.95 to
1.0, which is 0.050000000000000044 in floating point) is not "more than 0.05"; the
sketch cosines are accurate to about 0.002, so this changes no real decision.
"""
import numpy as np

RESTART_TYPES = ("Q", "K", "V", "mlp.dense_h_to_4h")
RESTART_COSINE = 0.9
JUMP = 0.05
PREVIOUS = {"step1000": "step512", "step72000": "step36000", "step143000": "step72000"}
COSINE_REVS = ["step512", "step1000", "step36000", "step72000", "step143000"]  # where the median is recorded
EMBED = "gpt_neox.embed_in.weight"


def restart_matrices(keys):
    """The keys ("<type>/<layer>") that count toward the median; embed_in and output projections do not."""
    return sorted(k for k in keys if k != EMBED and k.split("/")[0] in RESTART_TYPES)


def sketch_cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def restart_check(cosines, n_layers):
    """{median, n, above_threshold (condition (i) alone), embed_in_cosine (descriptive)} from {key: cosine}.

    The restart decision needs the previous checkpoint's median as well: is_restart."""
    keys = restart_matrices(cosines)
    expected = len(RESTART_TYPES) * n_layers
    if len(keys) != expected:
        raise ValueError(f"{len(keys)} restart matrices, expected {expected}")
    med = float(np.median([cosines[k] for k in keys]))
    return dict(types=list(RESTART_TYPES), n=len(keys), median=med, threshold=RESTART_COSINE,
                above_threshold=bool(med > RESTART_COSINE), embed_in_cosine=cosines.get(EMBED))


def is_restart(median, previous_median):
    """A9.11.2: {restart, condition_i, condition_ii, rise} from this checkpoint's and the previous one's medians."""
    rise = round(median - previous_median, 12)
    ci, cii = bool(median > RESTART_COSINE), bool(rise > JUMP)
    return dict(restart=ci and cii, condition_i=ci, condition_ii=cii, median=median,
                previous_median=previous_median, rise=rise, threshold=RESTART_COSINE, jump=JUMP)

"""The A9.7 (v) restart rule, with the matrix set of A9.9.

A restart at a checkpoint used by H6 (step72000, step143000) or H7 (step1000) is a
median sketch cosine with the matrix's own step0 above RESTART_COSINE, the median
taken over the restart matrices: Q, K, V and mlp.dense_h_to_4h in every layer
(A9.9: the literal reading of "all types except attention.dense and
mlp.dense_4h_to_h"). embed_in is excluded from the median; its cosine is
reported descriptively. Cosines come from the step-0 sketches saved by
step0_extension.py, at the positions of step0_extension.sketch_positions.
"""
import numpy as np

RESTART_TYPES = ("Q", "K", "V", "mlp.dense_h_to_4h")
RESTART_COSINE = 0.9
EMBED = "gpt_neox.embed_in.weight"


def restart_matrices(keys):
    """The keys ("<type>/<layer>") that count toward the median; embed_in and output projections do not."""
    return sorted(k for k in keys if k != EMBED and k.split("/")[0] in RESTART_TYPES)


def sketch_cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def restart_check(cosines, n_layers):
    """{median, n, restart, embed_in_cosine (descriptive)} from {key: cosine with own step0}."""
    keys = restart_matrices(cosines)
    expected = len(RESTART_TYPES) * n_layers
    if len(keys) != expected:
        raise ValueError(f"{len(keys)} restart matrices, expected {expected}")
    med = float(np.median([cosines[k] for k in keys]))
    return dict(types=list(RESTART_TYPES), n=len(keys), median=med, threshold=RESTART_COSINE,
                restart=bool(med > RESTART_COSINE), embed_in_cosine=cosines.get(EMBED))

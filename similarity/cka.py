from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _center(X: torch.Tensor) -> torch.Tensor:
    """Column-centre X: subtract per-feature mean across N samples."""
    return X - X.mean(dim=0, keepdim=True)


def _hsic(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Linear HSIC(X, Y) = ‖ Y^T X ‖_F²
    X: (N, p), Y: (N, q)  — must already be centred.
    Returns a scalar tensor (float64).
    """
    # (q, p) matrix; Frobenius norm squared = sum of squared elements
    M = Y.T @ X
    return (M * M).sum()


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Scalar linear CKA between two activation matrices.

    Parameters
    ----------
    X : Tensor (N, p)  activations from layer i of model A
    Y : Tensor (N, q)  activations from layer j of model B

    Returns
    -------
    float in [0, 1]
    """
    X = _center(X.double())
    Y = _center(Y.double())

    hsic_xy = _hsic(X, Y)
    hsic_xx = _hsic(X, X)
    hsic_yy = _hsic(Y, Y)

    denom = (hsic_xx * hsic_yy).sqrt()
    if denom < 1e-10:
        logger.warning("CKA denominator near zero — returning 0.0")
        return 0.0

    return float(hsic_xy / denom)


def compute_cka_matrix(
    acts_a: Dict[str, torch.Tensor],
    acts_b: Dict[str, torch.Tensor],
) -> Tuple[np.ndarray, float]:
    """
    Build the full (N_A × N_B) CKA similarity matrix for a model pair.

    Each cell [i, j] = CKA( layer_i of model_A, layer_j of model_B ).
    The global CKA score is the mean of all cells.

    Parameters
    ----------
    acts_a : Dict[str, Tensor]  layer activations from model A
    acts_b : Dict[str, Tensor]  layer activations from model B

    Returns
    -------
    matrix  : np.ndarray of shape (N_A, N_B), dtype float32
    cka_score : float — mean of the full matrix
    """
    layers_a = list(acts_a.keys())
    layers_b = list(acts_b.keys())
    n_a, n_b = len(layers_a), len(layers_b)

    matrix = np.zeros((n_a, n_b), dtype=np.float32)

    for i, la in enumerate(layers_a):
        Xa = acts_a[la]
        for j, lb in enumerate(layers_b):
            Xb = acts_b[lb]
            matrix[i, j] = linear_cka(Xa, Xb)

    cka_score = float(matrix.mean())
    logger.info(
        "CKA matrix computed: (%d × %d), mean_cka=%.4f",
        n_a, n_b, cka_score,
    )
    return matrix, cka_score


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    torch.manual_seed(42)

    N = 100

    X = torch.randn(N, 64)
    cka_self = linear_cka(X, X)
    assert abs(cka_self - 1.0) < 1e-5, f"Self-CKA should be 1.0, got {cka_self}"
    print(f"Test 1 (self-CKA)        : {cka_self:.6f}  ✓")

    X = torch.randn(N, 64)
    Y = torch.randn(N, 64)
    cka_rand = linear_cka(X, Y)
    print(f"Test 2 (random pair CKA) : {cka_rand:.6f}  (expected near 0)")

    acts_a = {f"conv{i}": torch.randn(N, 32) for i in range(4)}
    acts_b = {f"conv{i}": torch.randn(N, 48) for i in range(6)}
    mat, score = compute_cka_matrix(acts_a, acts_b)
    assert mat.shape == (4, 6), f"Expected (4,6), got {mat.shape}"
    assert 0.0 <= score <= 1.0, f"Score out of [0,1]: {score}"
    print(f"Test 3 (matrix shape)    : {mat.shape}  ✓")
    print(f"       (mean cka score)  : {score:.4f}")

    print("\nAll CKA unit tests PASSED")
    sys.exit(0)

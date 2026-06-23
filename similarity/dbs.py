from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def bresenham_line(
    n_rows: int,
    n_cols: int,
) -> List[Tuple[int, int]]:
    """
    Trace the line from (0, 0) to (n_rows-1, n_cols-1) through a grid of
    size (n_rows × n_cols) using Bresenham's integer algorithm.

    Parameters
    ----------
    n_rows : int   number of rows  (N_A layers in model A)
    n_cols : int   number of cols  (N_B layers in model B)

    Returns
    -------
    List of (row, col) integer coordinates on the Bresenham path.
    Length = max(n_rows, n_cols) — every step advances by at least 1 cell.
    """
    if n_rows <= 0 or n_cols <= 0:
        raise ValueError(f"Grid dimensions must be positive; got ({n_rows}, {n_cols})")

    if n_rows == 1 and n_cols == 1:
        return [(0, 0)]

    # Start and end points (inclusive)
    r0, c0 = 0, 0
    r1, c1 = n_rows - 1, n_cols - 1

    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1

    path: List[Tuple[int, int]] = []
    r, c = r0, c0

    if dc >= dr:
        err = 2 * dr - dc
        for _ in range(dc + 1):
            path.append((r, c))
            if err > 0:
                r += sr
                err -= 2 * dc
            err += 2 * dr
            c += sc
    else:
        err = 2 * dc - dr
        for _ in range(dr + 1):
            path.append((r, c))
            if err > 0:
                c += sc
                err -= 2 * dr
            err += 2 * dc
            r += sr

    seen = set()
    unique_path: List[Tuple[int, int]] = []
    for pt in path:
        if pt not in seen:
            seen.add(pt)
            unique_path.append(pt)

    return unique_path


def compute_dbs(
    cka_matrix: np.ndarray,
) -> Tuple[List[Tuple[int, int]], float]:
    """
    Compute the DBS score from a pre-computed CKA similarity matrix.

    Parameters
    ----------
    cka_matrix : np.ndarray of shape (N_A, N_B)
        Full pairwise CKA values from similarity/cka.py.

    Returns
    -------
    diagonal_indices : List[Tuple[int, int]]
        The (row, col) positions selected by the Bresenham path.
    dbs_score : float
        Mean CKA value at the diagonal positions.
    """
    n_a, n_b = cka_matrix.shape
    diagonal_indices = bresenham_line(n_a, n_b)

    values = np.array([cka_matrix[r, c] for r, c in diagonal_indices])
    dbs_score = float(values.mean())

    logger.info(
        "DBS: matrix=(%d×%d), diagonal_cells=%d, dbs_score=%.4f",
        n_a, n_b, len(diagonal_indices), dbs_score,
    )
    return diagonal_indices, dbs_score


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    np.random.seed(42)

    path_sq = bresenham_line(5, 5)
    assert path_sq == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)], f"Square diagonal failed: {path_sq}"
    print(f"Test 1 (5×5 square)  path: {path_sq}  ✓")

    path_58 = bresenham_line(5, 8)
    print(f"Test 2 (5×8 rect)    path: {path_58}")
    assert all(0 <= r < 5 and 0 <= c < 8 for r, c in path_58)
    assert path_58[0] == (0, 0) and path_58[-1] == (4, 7)
    print(f"                     start={path_58[0]}, end={path_58[-1]}  ✓")

    path_85 = bresenham_line(8, 5)
    assert path_85[0] == (0, 0) and path_85[-1] == (7, 4)
    print(f"Test 3 (8×5 rect)    start={path_85[0]}, end={path_85[-1]}  ✓")

    mat_ones = np.ones((5, 8), dtype=np.float32)
    indices, score = compute_dbs(mat_ones)
    assert abs(score - 1.0) < 1e-6, f"Expected DBS=1.0 on ones matrix, got {score}"
    print(f"Test 4 (DBS ones)    score: {score:.6f}  ✓")

    mat_rand = np.random.rand(6, 9).astype(np.float32)
    _, dbs = compute_dbs(mat_rand)
    global_mean = float(mat_rand.mean())
    print(f"Test 5 (random 6×9)  DBS={dbs:.4f}, global_mean={global_mean:.4f}  "
          f"(DBS selects {len(bresenham_line(6,9))} / {6*9} cells)")

    path_11 = bresenham_line(1, 1)
    assert path_11 == [(0, 0)], f"1×1 path should be [(0,0)]: {path_11}"
    print(f"Test 6 (1×1 edge)    path: {path_11}  ✓")

    print("\nAll DBS / Bresenham unit tests PASSED")
    sys.exit(0)

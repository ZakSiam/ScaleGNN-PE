#!/usr/bin/env python
"""CPU vs GPU equivalence for the matrix-free pivchol scan index.

The two backends run the same algorithm, so on a domain without near-degenerate pivots they
must agree exactly. They can diverge when residual variances are near-tied, because the
floating-point reduction order differs -- that is why ScanIndexer records meta["backend"]
and the runners key their caches by it. Skips cleanly when torch/CUDA are unavailable.

    python tests/test_scan_backend_equivalence.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_scan_accel import (_HAS_TORCH, assign_to_reps_matfree,
                              assign_to_reps_matfree_gpu, pivoted_cholesky_matfree,
                              pivoted_cholesky_matfree_gpu)


def unit_norm_sparse(n, vocab, nnz_per_row, seed=0):
    """Random non-negative sparse X with L2-unit rows, so K = X X^T has a unit diagonal."""
    from scipy.sparse import csr_matrix
    rng = np.random.RandomState(seed)
    indptr = np.arange(0, (n + 1) * nnz_per_row, nnz_per_row, dtype=np.int64)
    indices = rng.randint(0, vocab, size=n * nnz_per_row).astype(np.int64)
    data = rng.rand(n * nnz_per_row).astype(np.float64) + 0.1
    X = csr_matrix((data, indices, indptr), shape=(n, vocab))
    X.sum_duplicates()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    X = X.multiply(1.0 / norms[:, None]).tocsr()
    return X


def main():
    if not _HAS_TORCH:
        print("SKIP: torch not installed"); return 0
    import torch
    if not torch.cuda.is_available():
        print("SKIP: no CUDA device visible"); return 0

    failures = 0
    for n, vocab, nnz, m in [(2000, 500, 20, 64), (5000, 2000, 30, 128)]:
        X = unit_norm_sparse(n, vocab, nnz, seed=n)
        rc = pivoted_cholesky_matfree(X, m=m, unit_diag=True)
        rg = pivoted_cholesky_matfree_gpu(X, m=m, unit_diag=True)
        ac = assign_to_reps_matfree(X, rc, unit_diag=True)
        ag = assign_to_reps_matfree_gpu(X, rg, unit_diag=True)

        reps_ok = list(rc) == list(rg)
        asg_ok = np.array_equal(ac, ag)
        n_diff = int((ac != ag).sum())
        tag = "ok " if (reps_ok and asg_ok) else "FAIL"
        print(f"[{tag}] n={n:5d} vocab={vocab:5d} M={m:4d} | reps match={reps_ok} "
              f"| rep_of match={asg_ok} (diffs={n_diff}/{n})")
        if not (reps_ok and asg_ok):
            failures += 1

    # The first pivot is an N-way tie under unit_diag: both backends must pick index 0.
    X = unit_norm_sparse(1000, 300, 15, seed=7)
    assert pivoted_cholesky_matfree(X, m=1, unit_diag=True)[0] == 0
    assert pivoted_cholesky_matfree_gpu(X, m=1, unit_diag=True)[0] == 0
    print("[ok ] first pivot resolves to index 0 on both backends (N-way tie)")

    print("FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

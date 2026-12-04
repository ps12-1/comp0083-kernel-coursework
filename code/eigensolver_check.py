"""
COMP0083 kernel coursework, Section 2.1: check that the standard flop estimates
for the dense non-symmetric eigensolver apply to the matrix Lt Kt of exact COCO.

The estimates used in the write-up (about 10 n^3 flops for the eigenvalues and
25 n^3 with the Schur vectors) are for a general dense matrix: the work in the QR
algorithm depends on how quickly it converges. This script times the eigensolver
(np.linalg.eig, i.e. LAPACK's QR algorithm) on Lt Kt for the COCO data and on a
random dense matrix of the same size. Similar times mean that the general
estimates apply to Lt Kt. It also measures the flop rate of a plain matrix
product (2 n^3 flops), as a reference for the rate implied by the flop counts.

Run from the repository root or from this folder:

    python code/eigensolver_check.py

Times are wall-clock medians of three runs after a warm-up run, so they depend
on the machine.
"""

import os
import sys
import time

import numpy as np

# Reuse the data, kernel and centring of the main script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_dependence import make_data, gauss_kernel, centre_gram  # noqa: E402

N, SIGMA, REPEATS = 2000, 0.5, 3


def median_time(fun):
    """Median wall-clock time of fun() over REPEATS runs, after one warm-up run."""
    fun()
    ts = []
    for _ in range(REPEATS):
        t0 = time.perf_counter(); fun(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    # The matrix Lt Kt of exact COCO, for a sample of size N from the coursework model
    # (seed 2, as in the cost table of kernel_dependence.py).
    x, y = make_data(N, seed=2)
    Kt = centre_gram(gauss_kernel(x, x, SIGMA))
    Lt = centre_gram(gauss_kernel(y, y, SIGMA))
    A = Lt @ Kt
    # A random dense matrix of the same size, for comparison.
    B = np.random.default_rng(0).standard_normal((N, N))

    print(f"n = {N}: median time of the dense eigensolver ({REPEATS} runs after a warm-up)")
    for name, M in [("Lt Kt (COCO)", A), ("random dense matrix", B)]:
        t_vals = median_time(lambda: np.linalg.eigvals(M))     # eigenvalues only
        t_vecs = median_time(lambda: np.linalg.eig(M))         # eigenvalues and eigenvectors
        print(f"  {name:20s}  eigenvalues: {t_vals:5.2f} s   eigenvalues and eigenvectors: {t_vecs:5.2f} s")

    # Reference flop rate of this machine: the product Lt Kt costs n^2 (2n - 1) ~ 2 n^3 flops.
    t_prod = median_time(lambda: Lt @ Kt)
    print(f"  matrix product Lt Kt: {t_prod:.3f} s, i.e. {2 * N ** 3 / t_prod / 1e9:.0f} GFLOP/s")


if __name__ == "__main__":
    main()

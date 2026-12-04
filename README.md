# COMP0083 kernel coursework: Sections 1 and 2

Code for the experiments in Sections 1 and 2 of the COMP0083 kernel coursework:
feature spaces, COCO with incomplete Cholesky, and kernel CCA.

## Contents

| File | What it does |
|------|--------------|
| `code/kernel_dependence.py` | Section 2. Exact COCO, COCO with incomplete Cholesky (partial Gram–Schmidt in feature space), and regularised kernel CCA (eq. (8) of the coursework). Produces every number, table and figure of Section 2. |
| `code/ring_features.py` | Section 1.1. Simulates data resembling Figure 1 of the coursework and plots it in the input space and in the feature space $(x_1^2, x_2^2)$. |
| `code/checks.py` | Numerical checks of every derivation in Sections 1 and 2 (65 checks). |

## Running

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
cd code
python ring_features.py        # Figure 1.1
python kernel_dependence.py    # Figures 2.1-2.3 and all Section 2 results (about two minutes)
python checks.py               # verification; prints "65/65 checks passed"
```

Figures are written to `figs/`. All random seeds are fixed, so the results are reproducible.
Timings depend on the machine.

## Setting

- Data: $x = \sin t + n_1$, $y = \cos t + n_2$, with $t \sim U[0, 2\pi]$ and
  $n_1, n_2 \sim \mathcal N(0, 0.01^2)$; $n = 500$ for the main results.
- Kernels: Gaussian, $k(x, x') = \exp(-(x - x')^2 / (2\sigma^2))$ with $\sigma = 0.5$.
- Incomplete Cholesky stopping threshold: $\eta = 10^{-6}$ (11 pivots for each variable).

## Main results

| Quantity | Value |
|----------|-------|
| Exact COCO | 0.139973 |
| COCO with incomplete Cholesky | 0.139973 (difference below $5 \times 10^{-10}$) |
| Correlation of the COCO-mapped sample $(f(x_i), g(y_i))$ | 0.913 |
| Correlation of the kernel CCA-mapped sample ($\kappa = 1$) | 0.998 |
| Correlation of the raw sample $(x_i, y_i)$ | -0.007 |

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

# COMP0083 kernel coursework: code for Sections 1 and 2

Code for the figures and experiments in the COMP0083 kernel coursework.

| Script | Section | What it does | Output |
|--------|---------|--------------|--------|
| `code/ring_features.py` | 1.1 | Illustrates the feature map $\phi(x) = [x_1^2, x_2^2]$ on a simulated sample that looks like the ring dataset, with the linear classifier $x_1^2 + x_2^2 = 20$ | `figs/ring_features.pdf` (Figure 1.1) |
| `code/kernel_dependence.py` | 2.1, 2.2 | Exact COCO; COCO with incomplete Cholesky (witness functions restricted to the span of the pivot feature maps), with operation counts and timings; regularised kernel CCA, eq. (8) of the coursework | all numbers and tables of Section 2, `figs/coco.pdf` (Figure 2.1), `figs/kcca.pdf` (Figure 2.2) |

Both scripts are commented throughout, and each function's docstring refers to the
corresponding result in the write-up.

## Running

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python code/ring_features.py       # about one second
python code/kernel_dependence.py   # about two minutes
```

The scripts can be run from the repository root or from `code/`. Figures are written to
`figs/` and the numbers are printed. All random seeds are fixed, so the results are
reproducible; only the timings depend on the machine.

## Setting

- **Section 1.1.** The coursework gives the ring dataset only as a figure, so
  `ring_features.py` draws a simulated sample that resembles it (200 points around the
  origin and 200 points in a ring of radius about 6.5 to 9). It is an illustration only.
- **Section 2.** Data: $x = \sin t + n_1$, $y = \cos t + n_2$, with $t \sim U[0, 2\pi]$ and
  $n_1, n_2 \sim \mathcal N(0, 0.01^2)$, all independent; $n = 500$ for the main results.
  Kernels: Gaussian, $k(x, x') = \exp(-(x - x')^2 / (2\sigma^2))$ with $\sigma = 0.5$.
  Incomplete Cholesky stopping threshold: $\eta = 10^{-6}$ (11 pivots for each variable).

## Main results (Section 2)

| Quantity | Value |
|----------|-------|
| Exact COCO | 0.139973 |
| COCO with incomplete Cholesky | 0.139973 (difference below $5 \times 10^{-10}$) |
| Correlation of the COCO-mapped sample $(f(x_i), g(y_i))$ | 0.913 |
| Correlation of the kernel CCA-mapped sample ($\kappa = 1$) | 0.998 |
| Correlation of the raw sample $(x_i, y_i)$ | -0.007 |

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

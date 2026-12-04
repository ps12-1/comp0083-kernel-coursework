# COMP0083 kernel coursework: Section 2

Code for the experiments in Section 2 of the COMP0083 kernel coursework: COCO with
incomplete Cholesky, and kernel CCA.

`code/kernel_dependence.py` implements

- exact COCO, from the full Gram matrices;
- COCO with incomplete Cholesky (partial Gram–Schmidt in feature space), with the witness
  functions restricted to the span of the pivot feature maps;
- regularised kernel CCA, eq. (8) of the coursework;

and produces every number, table and figure of Section 2.

## Running

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
cd code
python kernel_dependence.py    # about two minutes
```

The figures are written to `figs/` and the numbers are printed. All random seeds are fixed, so
the results are reproducible; timings depend on the machine.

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

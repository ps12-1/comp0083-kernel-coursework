# COMP0083 kernel coursework: code for Sections 1 and 2

Code for the figures and experiments in the COMP0083 kernel coursework.

| Script | Section | What it does | Output |
|--------|---------|--------------|--------|
| `code/ring_features.py` | 1.1 | Illustrates the feature map $\phi(x) = [x_1^2, x_2^2]$ on a simulated sample that looks like the ring dataset, with the linear classifier $x_1^2 + x_2^2 = 20$ | `figs/ring_features.pdf` (Figure 1.1) |
| `code/kernel_dependence.py` | 2.1, 2.2 | Exact COCO; COCO with incomplete Cholesky (witness functions restricted to the span of the pivot feature maps), with operation counts and timings; regularised kernel CCA, eq. (8) of the coursework | all numbers and tables of Section 2, `figs/coco.pdf` (Figure 2.1), `figs/kcca.pdf` (Figure 2.2) |
| `code/eigensolver_check.py` | 2.1 | Times the dense eigensolver on the matrix $\tilde L\tilde K$ of exact COCO and on a random matrix of the same size, to check that the standard flop estimates apply, and measures the flop rate of a plain matrix product | eigensolver timings and matrix-product flop rate in the cost discussion |

All scripts are commented throughout, and each function's docstring refers to the
corresponding result in the write-up.

## Running

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python code/ring_features.py       # about one second
python code/kernel_dependence.py   # about four to five minutes
python code/eigensolver_check.py   # about one minute
```

The scripts can be run from the repository root or from `code/`. Figures are written to
`figs/` and the numbers are printed. All random seeds are fixed, so the results are
reproducible; only the timings depend on the machine.

Operation counts are in flops (one floating-point addition, subtraction, multiplication or
division); kernel evaluations are counted separately. Times are wall-clock times on one core
(single-threaded OpenBLAS): the median of five runs after a warm-up run, with the spread
(max - min) / median of the five runs in brackets.

## Setting

- **Section 1.1.** The coursework gives the ring dataset only as a figure, so
  `ring_features.py` draws a simulated sample that resembles it (200 points around the
  origin and 200 points in a ring of radius about 6.5 to 9). It is an illustration only.
- **Section 2.** Data: $x = \sin t + n_1$, $y = \cos t + n_2$, with $t \sim U[0, 2\pi]$ and
  $n_1, n_2 \sim \mathcal N(0, 0.01^2)$, all independent; $n = 500$ for the main results.
  Kernels: Gaussian, $k(x, x') = \exp(-(x - x')^2 / (2\sigma^2))$ with $\sigma = 0.5$.
  Incomplete Cholesky stopping threshold: $\eta = 10^{-6}$ (11 pivots for each variable).

## Results

These are the results reported in the write-up; running the scripts reproduces every
number below exactly, except the timings, which depend on the machine.

### Section 1.1

On the simulated sample, the largest distance of a cross from the origin is 3.81 and the
smallest distance of a circle is 5.88, so the classifier $x_1^2 + x_2^2 = 20$ (radius
$\sqrt{20} \approx 4.5$) makes no errors.

### Section 2.1: COCO (Result 2.1(e)), $n = 500$, $\sigma = 0.5$, $\eta = 10^{-6}$

| Quantity | Value |
|----------|-------|
| Pivots | $T_x = T_y = 11$ |
| COCO with incomplete Cholesky | 0.139973 |
| Exact COCO minus incomplete Cholesky COCO | $4.7 \times 10^{-10}$ |
| Largest difference between the incomplete Cholesky and exact witnesses on a grid | $1.4 \times 10^{-7}$ |
| Correlation of the mapped sample $(f(x_i), g(y_i))$ | 0.913 |
| Correlation of the raw sample $(x_i, y_i)$ | -0.007 |
| $\mathrm{corr}(f(x_i), x_i^2)$, $\mathrm{corr}(g(y_i), y_i^2)$ | 0.978, -0.978 |

### Section 2.1: cost as $n$ grows (Table 2.2), $T_x = T_y = T$

Flops and times cover the COCO value together with the witness coefficients. Exact: $27n^3$
(product and Schur decomposition with Schur vectors). Incomplete Cholesky (IC):
$n(T_x+1)^2 + n(T_y+1)^2 + 2n(T_x+T_y) + T_xT_y(2n-1) + 21T^3$.

| $n$ | $T$ | flops, exact | flops, IC | time, exact (s) | time, IC (ms) | COCO | COCO, IC |
|-----|-----|--------------|-----------|-----------------|---------------|------|----------|
| 250     | 11 | $4.2 \times 10^{8}$  | $1.7 \times 10^{5}$ | 0.038 (4%)  | 0.58 (18%) | 0.143240 | 0.143240 |
| 500     | 11 | $3.4 \times 10^{9}$  | $3.1 \times 10^{5}$ | 0.139 (47%) | 0.64 (35%) | 0.140365 | 0.140365 |
| 1000    | 11 | $2.7 \times 10^{10}$ | $6.0 \times 10^{5}$ | 0.857 (17%) | 0.52 (47%) | 0.136922 | 0.136922 |
| 2000    | 11 | $2.2 \times 10^{11}$ | $1.2 \times 10^{6}$ | 5.35 (14%)  | 0.82 (6%)  | 0.138851 | 0.138851 |
| 4000    | 11 | $1.7 \times 10^{12}$ | $2.3 \times 10^{6}$ | 36.8 (11%)  | 1.40 (13%) | 0.137504 | 0.137504 |
| 10000   | 11 | –                     | $5.8 \times 10^{6}$ | –           | 3.67 (34%) | –        | 0.137580 |
| 100000  | 11 | –                     | $5.7 \times 10^{7}$ | –           | 42.5 (13%) | –        | 0.138690 |

Each row uses its own sample of size $n$ (seed 2), different from the $n = 500$ sample above.
The exact method is not run for $n \ge 10^4$.

Eigensolver check (`eigensolver_check.py`, $n = 2000$, median of three runs): eigenvalues
3.2 s on $\tilde L\tilde K$ against 3.3 s on a random dense matrix; with the eigenvectors,
5.0 s against 5.4 s. A plain matrix product runs at 58 GFLOP/s on the same machine, and the
exact COCO times at $n = 4000$ correspond to 47 GFLOP/s by the $27n^3$ count.

### Section 2.2: regularised kernel CCA (Table 2.3), same sample as Section 2.1

| $\kappa$ | $n\lambda_{\max}$ | $\mathrm{corr}(f(x_i), g(y_i))$ | $\mathrm{corr}(f(x_i), x_i^2)$ |
|----------|-------------------|---------------------------------|--------------------------------|
| $10^{-3}$ | 0.998642 | 0.9987 | 0.9973 |
| $10^{-1}$ | 0.996254 | 0.9985 | 0.9991 |
| $1$       | 0.977534 | 0.9978 | 0.9989 |
| $10$      | 0.843136 | 0.9799 | 0.9950 |
| COCO      | –        | 0.9130 | 0.9780 |

For reference, $\mathrm{corr}(x_i^2, -y_i^2) = 0.9983$ on this sample.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

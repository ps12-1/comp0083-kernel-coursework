"""
COMP0083 kernel coursework, Section 2: kernel dependence detection.

This script produces every number, table and figure of Section 2 of the write-up:

  * COCO computed exactly from the dense n x n centred Gram matrices (Section 2.1);
  * COCO approximated with incomplete Cholesky, i.e. a partial Gram-Schmidt
    procedure in feature space (Shawe-Taylor & Cristianini, Section 5.2,
    Algorithm 5.12 / Code Fragment 5.4), together with its operation counts
    and timings (Section 2.1);
  * regularised kernel CCA, the generalised eigenvalue problem (8) of the
    coursework, compared with COCO (Section 2.2).

Notation follows the write-up: x_i, y_i are the samples, K and L the Gram
matrices, H = I - (1/n) 1 1^T the centring matrix, Kt = HKH and Lt = HLH.

Run from the repository root or from this folder:

    python code/kernel_dependence.py

It prints all results to the terminal and writes figs/coco.pdf and figs/kcca.pdf.
All random seeds are fixed, so every number except the timings is reproducible.
"""

import os
import time

import numpy as np
import scipy.linalg as sla
import matplotlib

matplotlib.use("Agg")  # draw to files only; no display is needed
import matplotlib.pyplot as plt

# Figures are written to <repository>/figs, whatever the current working directory.
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")

# Colours: blue for COCO, orange for COCO when it is compared with kernel CCA,
# and a one-hue blue ramp (light -> dark) for increasing values of kappa.
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


# ----------------------------------------------------------------------------
# Data and kernel
# ----------------------------------------------------------------------------

def make_data(n, noise_sd=0.01, seed=0):
    """
    Draw n pairs from the model of the coursework:

        x = sin(t) + n1,   y = cos(t) + n2,
        t ~ U([0, 2 pi]),  n1, n2 ~ N(0, noise_sd^2),

    with t, n1 and n2 mutually independent. The points lie close to the unit
    circle, so x and y are dependent although they are (almost) uncorrelated.
    """
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 2 * np.pi, n)
    x = np.sin(t) + noise_sd * rng.standard_normal(n)
    y = np.cos(t) + noise_sd * rng.standard_normal(n)
    return x, y


def gauss_kernel(a, b, sigma):
    """
    Gaussian kernel matrix for 1-d inputs:

        k(a_i, b_j) = exp(-(a_i - b_j)^2 / (2 sigma^2)).

    a has length m and b has length p; the result is m x p.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(1, -1)
    return np.exp(-((a - b) ** 2) / (2.0 * sigma ** 2))


def centre_gram(K):
    """
    Centred Gram matrix Kt = HKH, with H = I - (1/n) 1 1^T.

    Entry (i, j) of HKH is K_ij minus the mean of row i, minus the mean of
    column j, plus the overall mean. Computing it this way costs O(n^2),
    instead of the 4 n^3 flops of two matrix products.
    """
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()


# ----------------------------------------------------------------------------
# Incomplete Cholesky = incomplete Gram-Schmidt in feature space
# ----------------------------------------------------------------------------

def incomplete_cholesky(x, sigma, eta, max_rank=None):
    """
    Incomplete Cholesky of the Gaussian Gram matrix of x: Code Fragment 5.4 of
    Shawe-Taylor & Cristianini (Section 5.2), the dual implementation of partial
    Gram-Schmidt orthonormalisation in feature space.

    The algorithm builds an orthonormal basis q_1, ..., q_T of the span of a few
    "pivot" feature maps phi(x_j), j in I, choosing the pivots greedily. It keeps,
    for every point, the squared norm of the part of phi(x_i) not yet explained,

        d_i = || phi(x_i) - sum_{t<j} <q_t, phi(x_i)> q_t ||^2,

    and at step j:
      1. takes as pivot the point with the largest residual, i_j = argmax_i d_i,
         and sets nu_j = sqrt(d_{i_j});
      2. adds the normalised residual of that point as the new basis vector q_j;
      3. computes the coordinate of every point along q_j,
             R[j, i] = <q_j, phi(x_i)>
                     = (k(x_{i_j}, x_i) - sum_{t<j} R[t, i_j] R[t, i]) / nu_j,
         and updates the residuals, d_i <- d_i - R[j, i]^2 (Pythagoras).
    It stops as soon as max_i d_i <= eta.

    Returns
    -------
    R   : (T, n) array. Column i holds the coordinates of the projection of
          phi(x_i) onto the pivot span, in the basis q_1..q_T, so K ~= R^T R
          with entrywise error at most eta.
    piv : (T,) array of pivot indices i_1, ..., i_T (in pivot order).
    nu  : (T,) array of nu_1, ..., nu_T (the diagonal of R[:, piv]).

    Only T columns of K are ever evaluated, so time is O(n T^2) and memory O(n T).

    Correspondence with Code Fragment 5.4 (variable names in brackets):
      d = diag(K) [d], pivot via argmax of d [max(d) -> a, I(j+1)],
      loop while the largest residual exceeds eta [while a > eta],
      nu_j = sqrt(a) [nu(j)], R[j, i] as above [R(j,i)], d_i -= R[j, i]^2 [d(i)].
    The arithmetic is the same; the only differences are practical: kernel
    columns are computed on demand instead of storing the full K, R is grown in
    blocks instead of being preallocated as n x n, and the pivot's residual is set
    to exactly zero to avoid round-off.
    """
    n = len(x)
    if max_rank is None:
        max_rank = n
    # Initial residuals d_i = k(x_i, x_i), which is 1 for the Gaussian kernel.
    d = np.ones(n)
    # R is allocated in blocks of rows and grown only when needed, so memory stays O(nT).
    R = np.zeros((min(32, max_rank), n))
    piv, nu = [], []
    j = 0
    while j < max_rank:
        i_j = int(np.argmax(d))          # step 1: pivot = largest residual
        a = d[i_j]
        if a <= eta:                     # every residual is now at most eta: stop
            break
        if j == R.shape[0]:              # grow R by another block of rows
            R = np.vstack([R, np.zeros((min(R.shape[0], max_rank - j), n))])
        nu_j = np.sqrt(a)
        # step 3: one new kernel column (n kernel evaluations) and about 2jn flops
        k_col = gauss_kernel(x, x[i_j], sigma).ravel()
        R[j, :] = (k_col - R[:j, :].T @ R[:j, i_j]) / nu_j
        d = d - R[j, :] ** 2             # Pythagoras: residuals shrink by R[j, i]^2
        d[i_j] = 0.0                     # the pivot is now explained exactly (avoids round-off)
        piv.append(i_j)
        nu.append(nu_j)
        j += 1
    return R[:j, :], np.array(piv), np.array(nu)


def ic_features(x_new, x_train, R, piv, nu, sigma):
    """
    Incomplete Cholesky features r(x) = Q^T phi(x) of new points.

    Uses the recursion for a new example at the end of Code Fragment 5.4
    [r(j) = (k(I(j)) - r'*R(:,I(j)))/nu(j)],

        r_j(x) = (k(x_{i_j}, x) - sum_{t<j} R[t, i_j] r_t(x)) / nu_j,   j = 1..T,

    which is forward substitution for the triangular system R_I^T r(x) = k_I(x),
    where R_I = R[:, piv] is upper triangular with diagonal nu. Each new point
    costs T kernel evaluations and about T^2 flops. Returns a (T, m) array for m
    new points.
    """
    T = R.shape[0]
    k_piv = gauss_kernel(x_train[piv], x_new, sigma)            # (T, m): k(x_{i_j}, x)
    r = np.zeros((T, len(np.atleast_1d(x_new))))
    for j in range(T):
        r[j] = (k_piv[j] - R[:j, piv[j]] @ r[:j]) / nu[j]
    return r


# ----------------------------------------------------------------------------
# COCO
# ----------------------------------------------------------------------------

def coco_ic(x, y, sigma_x, sigma_y, eta=1e-6):
    """
    COCO with incomplete Cholesky (Result 2.1(b) of the write-up).

    The witnesses are restricted to the pivot spans, f = Q_x a and g = Q_y b,
    so that ||f|| = ||a||, ||g|| = ||b|| and <f, C_XY g> = a^T Ct b, with

        Ct = (1/n) (R_x H)(R_y H)^T,     a T_x x T_y matrix.

    COCO_IC is the largest singular value of Ct, and a, b are its leading left and
    right singular vectors. Multiplying by H on the right subtracts the mean of
    each row of R, so Ct is the sample cross-covariance of the new features.

    Returns a dict with the estimate ('coco'), all singular values ('sv'), the
    vectors a and b, the witness functions f and g (callables on arrays of new
    points), the ranks Tx, Ty, and the factors and pivots.
    """
    n = len(x)
    Rx, Ix, nux = incomplete_cholesky(x, sigma_x, eta)
    Ry, Iy, nuy = incomplete_cholesky(y, sigma_y, eta)
    Rxc = Rx - Rx.mean(1, keepdims=True)                         # R_x H
    Ryc = Ry - Ry.mean(1, keepdims=True)                         # R_y H
    C = Rxc @ Ryc.T / n                                          # Ct, T_x x T_y
    U, s, Vt = np.linalg.svd(C)
    a, b = U[:, 0], Vt[0, :]                                     # leading singular vectors

    def f(xq):
        """Witness f(x) = a^T r^x(x), evaluated at the points xq."""
        return a @ ic_features(xq, x, Rx, Ix, nux, sigma_x)

    def g(yq):
        """Witness g(y) = b^T r^y(y), evaluated at the points yq."""
        return b @ ic_features(yq, y, Ry, Iy, nuy, sigma_y)

    return dict(coco=s[0], sv=s, a=a, b=b, f=f, g=g, Tx=len(Ix), Ty=len(Iy),
                Rx=Rx, Ry=Ry, Ix=Ix, Iy=Iy)


def coco_exact(x, y, sigma_x, sigma_y):
    """
    Exact COCO from the full n x n centred Gram matrices (Result 2.1(a)).

    COCO = (1/n) lambda_max(Lt Kt)^{1/2}. If alpha is an eigenvector of Lt Kt
    with eigenvalue n^2 gamma^2 > 0, then (alpha, beta) with
    beta = Kt alpha / (n gamma) satisfies both rows of the generalised
    eigenvalue problem of the coursework with eigenvalue gamma. Scaling alpha so
    that alpha^T Kt alpha = 1 (i.e. ||f|| = 1) then also gives beta^T Lt beta = 1.

    Returns a dict with the value ('coco'), the coefficients alpha and beta, the
    witness functions f and g, and the centred Gram matrices.
    """
    n = len(x)
    Kt = centre_gram(gauss_kernel(x, x, sigma_x))
    Lt = centre_gram(gauss_kernel(y, y, sigma_y))
    # Lt Kt is not symmetric, so a general eigensolver is used; its top eigenvalue
    # is real and non-negative (it equals n^2 times the squared top singular value).
    w, V = np.linalg.eig(Lt @ Kt)
    i = np.argmax(w.real)
    gamma = np.sqrt(w[i].real) / n
    alpha = V[:, i].real
    alpha /= np.sqrt(alpha @ Kt @ alpha)                         # ||f||_F = 1
    beta = Kt @ alpha / (n * gamma)                              # then ||g||_G = 1 too

    def f(xq):
        """Witness f(x) = sum_i alpha_i [k(x_i, x) - (1/n) sum_j k(x_j, x)]."""
        Kq = gauss_kernel(x, xq, sigma_x)                         # (n, m)
        return alpha @ (Kq - Kq.mean(0, keepdims=True))

    def g(yq):
        """Witness g(y) = sum_i beta_i [l(y_i, y) - (1/n) sum_j l(y_j, y)]."""
        Lq = gauss_kernel(y, yq, sigma_y)
        return beta @ (Lq - Lq.mean(0, keepdims=True))

    return dict(coco=gamma, alpha=alpha, beta=beta, f=f, g=g, Kt=Kt, Lt=Lt)


# ----------------------------------------------------------------------------
# Regularised kernel CCA, equation (8) of the coursework
# ----------------------------------------------------------------------------

def kcca(x, y, sigma_x, sigma_y, kappa, jitter=1e-10):
    """
    Regularised kernel CCA (Result 2.2(c)): the top eigenpair of

        [0, Kt Lt / n; Lt Kt / n, 0] [alpha; beta]
            = lam [Kt^2 + kappa Kt, 0; 0, Lt^2 + kappa Lt] [alpha; beta],

    written U a = lam V a. The regularised canonical correlation is rho = n * lam.

    scipy.linalg.eigh needs V to be positive definite, but V is singular along the
    constant vectors (Kt 1 = 0) and, for a Gaussian kernel, numerically singular in
    many other directions. We therefore add eps * I to V, with
    eps = jitter * trace(V) / (2n). This cannot create a spurious top solution:
    adding eps * I can only lower each positive Rayleigh quotient a^T U a / a^T V a,
    and wherever a^T V a = 0 we have Kt alpha = 0 and Lt beta = 0, hence U a = 0.

    The eigenvector returned by eigh is scaled so that a^T (V + eps I) a = 1, not
    to the constraint value n; this does not matter, because canonical functions
    are only defined up to scale and are standardised before they are compared.
    """
    n = len(x)
    Kt = centre_gram(gauss_kernel(x, x, sigma_x))
    Lt = centre_gram(gauss_kernel(y, y, sigma_y))
    Z = np.zeros((n, n))
    U = np.block([[Z, Kt @ Lt / n], [Lt @ Kt / n, Z]])
    V = np.block([[Kt @ Kt + kappa * Kt, Z], [Z, Lt @ Lt + kappa * Lt]])
    # U and V are symmetric in exact arithmetic; symmetrise to remove round-off.
    U = 0.5 * (U + U.T)
    V = 0.5 * (V + V.T) + jitter * np.trace(V) / (2 * n) * np.eye(2 * n)
    # Only the largest eigenpair is needed (index 2n - 1 in ascending order).
    lam, W = sla.eigh(U, V, subset_by_index=[2 * n - 1, 2 * n - 1])
    alpha, beta = W[:n, 0], W[n:, 0]

    def f(xq):
        """Canonical function f(x) = sum_i alpha_i [k(x_i, x) - (1/n) sum_j k(x_j, x)]."""
        Kq = gauss_kernel(x, xq, sigma_x)
        return alpha @ (Kq - Kq.mean(0, keepdims=True))

    def g(yq):
        """Canonical function g(y) = sum_i beta_i [l(y_i, y) - (1/n) sum_j l(y_j, y)]."""
        Lq = gauss_kernel(y, yq, sigma_y)
        return beta @ (Lq - Lq.mean(0, keepdims=True))

    return dict(lam=lam[0], rho=n * lam[0], alpha=alpha, beta=beta, f=f, g=g,
                Kt=Kt, Lt=Lt)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def corr(u, v):
    """Sample (Pearson) correlation of two vectors."""
    return float(np.corrcoef(u, v)[0, 1])


def fix_sign(f_vals_at_edge, f_vals_at_zero):
    """
    Sign convention for plotting. Witnesses and canonical functions are only
    defined up to a common sign flip of (f, g); we choose the sign that makes f
    larger at the edge (x = 1) than in the middle (x = 0), i.e. U-shaped.
    Returns +1 or -1.
    """
    return 1.0 if f_vals_at_edge > f_vals_at_zero else -1.0


# Flop counts (Table 2.2 of the write-up). A flop is one floating-point addition,
# subtraction, multiplication or division (Golub & Van Loan, Section 1.1.15).
# Kernel evaluations are counted separately, not as flops. Both counts cover
# exactly what is timed in main(): the COCO value AND the witness coefficients.

def flops_exact(n):
    """
    Flops of coco_exact (leading order): n^2 (2n - 1) ~ 2 n^3 for the product
    Lt Kt, plus about 25 n^3 for the QR algorithm computing the real Schur form and
    the Schur vectors (Templates, Section 7.3), which np.linalg.eig needs in order
    to return eigenvectors. This is a lower estimate: back-substituting the
    eigenvectors from the Schur form adds a further O(n^3), and centring adds O(n^2).
    (The COCO value alone needs about 2 n^3 + 10 n^3 = 12 n^3.)
    """
    return 2 * n ** 3 + 25 * n ** 3


def flops_svd_full(m, k):
    """
    Flops of a full SVD (singular values and both sets of singular vectors) of an
    m x k matrix with the Golub-Reinsch algorithm (Golub & Van Loan): with
    p = max(m, k) and q = min(m, k), 4 p^2 q + 8 p q^2 + 9 q^3, i.e. 21 T^3 for T x T.
    """
    p, q = max(m, k), min(m, k)
    return 4 * p ** 2 * q + 8 * p * q ** 2 + 9 * q ** 3


def flops_ic(n, Tx, Ty):
    """
    Flops of coco_ic, counted operation by operation from the code:
      * incomplete_cholesky: step j (j previous rows) costs n (2j - 1) for the
        product R[:j].T @ R[:j, i_j] (0 for j = 0), plus n for the subtraction,
        n for the division and 2n for the residual update; summed over the T steps
        this is exactly n (T + 1)^2, for each variable;
      * centring the rows of R_x and R_y: 2 n (Tx + Ty) (row means and subtraction);
      * the product Ct = (R_x H)(R_y H)^T / n: Tx Ty (2n - 1);
      * the full SVD of the Tx x Ty matrix Ct: flops_svd_full(Tx, Ty).
    """
    return (n * (Tx + 1) ** 2 + n * (Ty + 1) ** 2 + 2 * n * (Tx + Ty)
            + Tx * Ty * (2 * n - 1) + flops_svd_full(Tx, Ty))


def standardise(fun, sample):
    """
    Return the function q -> (fun(q) - mean) / sd, where mean and sd are taken
    over fun(sample). Used to compare functions that are only defined up to shift
    and scale (canonical functions and witnesses).
    """
    v = fun(sample)
    mu, sd = v.mean(), v.std()
    return lambda q: (fun(q) - mu) / sd


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------

def main():
    os.makedirs(FIGDIR, exist_ok=True)
    # Figures are drawn at the printed text width (6.3 in), so 9 pt here is 9 pt on the page.
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.8, "lines.linewidth": 1.6})

    # Main sample and kernel width used throughout Sections 2.1 and 2.2.
    n = 500
    sig = 0.5
    x, y = make_data(n, seed=1)
    grid = np.linspace(-1.1, 1.1, 400)            # where the functions are plotted
    print(f"n = {n}, sigma = {sig}, raw corr(x, y) = {corr(x, y):+.3f}")
    iu = np.triu_indices(n, 1)                    # all pairs i < j
    print("median |x_i - x_j| = %.2f, median |y_i - y_j| = %.2f"
          % (np.median(np.abs(x[:, None] - x[None, :])[iu]), np.median(np.abs(y[:, None] - y[None, :])[iu])))

    # ------------------------------------------------------------------
    # Section 2.1: COCO with incomplete Cholesky, compared with exact COCO
    # ------------------------------------------------------------------
    ex = coco_exact(x, y, sig, sig)
    ic = coco_ic(x, y, sig, sig, eta=1e-6)
    # Same sign convention for both, so that the witness functions can be compared.
    sx = fix_sign(ic["f"](np.array([1.0]))[0], ic["f"](np.array([0.0]))[0])
    sx_e = fix_sign(ex["f"](np.array([1.0]))[0], ex["f"](np.array([0.0]))[0])
    fx_ic, gy_ic = sx * ic["f"](x), sx * ic["g"](y)      # the mapped sample (f(x_i), g(y_i))
    print(f"\nexact COCO = {ex['coco']:.6f}")
    print(f"IC COCO    = {ic['coco']:.6f}  (T_x = {ic['Tx']}, T_y = {ic['Ty']}, eta = 1e-6)")
    print(f"COCO - COCO_IC = {ex['coco'] - ic['coco']:.2e}")
    print(f"max |f_IC - f_exact| on grid = {np.max(np.abs(sx * ic['f'](grid) - sx_e * ex['f'](grid))):.2e}")
    print(f"max |g_IC - g_exact| on grid = {np.max(np.abs(sx * ic['g'](grid) - sx_e * ex['g'](grid))):.2e}")
    print(f"corr(f(x), g(y)) = {corr(fx_ic, gy_ic):+.4f}")
    print(f"corr(f(x), x^2) = {corr(fx_ic, x**2):+.4f}, corr(g(y), y^2) = {corr(gy_ic, y**2):+.4f}")

    # Figure 2.1 (figs/coco.pdf): (a) the sample, (b), (c) the witnesses from
    # incomplete Cholesky with the exact ones overlaid, (d) the mapped sample.
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.2), constrained_layout=True)
    ax = axs[0, 0]
    ax.plot(x, y, ".", ms=2.5, color=BLUE)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_aspect("equal")
    ax.set_title(f"(a) sample, $n={n}$: $\\mathrm{{corr}}(x,y)={corr(x, y):.3f}$")
    for ax, fun_ic, fun_ex, var, nm in [(axs[0, 1], ic["f"], ex["f"], "x", "f"),
                                        (axs[1, 0], ic["g"], ex["g"], "y", "g")]:
        ax.plot(grid, sx * fun_ic(grid), color=BLUE, lw=2.2, label="incomplete Cholesky")
        ax.plot(grid, sx_e * fun_ex(grid), "--", color="k", lw=1.1, label="exact")
        ax.set_xlabel(f"${var}$"); ax.set_ylabel(f"${nm}({var})$")
        ax.legend(frameon=False, loc="upper center" if nm == "f" else "lower center")
    axs[0, 1].set_title("(b) witness $f$")
    axs[1, 0].set_title("(c) witness $g$")
    ax = axs[1, 1]
    ax.plot(fx_ic, gy_ic, ".", ms=2.5, color=BLUE)
    ax.set_xlabel("$f(x_i)$"); ax.set_ylabel("$g(y_i)$")
    ax.set_title(f"(d) mapped sample: $\\mathrm{{corr}}={corr(fx_ic, gy_ic):.3f}$")
    fig.savefig(os.path.join(FIGDIR, "coco.pdf")); plt.close(fig)

    # ------------------------------------------------------------------
    # Section 2.1: cost as n grows (Table 2.2): operation counts and timings
    # ------------------------------------------------------------------
    # Wall-clock times (time.perf_counter) of computing the COCO value and the
    # witness coefficients. After one warm-up call, each method is run REPEATS
    # times and the median is reported, together with the relative spread
    # (max - min) / median over the repeats. Exact COCO is only run up to n = 4000.
    REPEATS = 5

    def timed(fun):
        fun()                                      # warm-up (not timed)
        ts = []
        for _ in range(REPEATS):
            t0 = time.perf_counter(); out = fun(); ts.append(time.perf_counter() - t0)
        ts = np.array(ts)
        return out, np.median(ts), (ts.max() - ts.min()) / np.median(ts)

    print("\n     n  T_x T_y  flops exact  flops IC   t_exact(s) spread  t_IC(ms) spread  COCO_ex   COCO_IC")
    for nn in [250, 500, 1000, 2000, 4000, 10_000, 100_000]:
        xx, yy = make_data(nn, seed=2)            # a separate sample of size nn for each row
        r, t_ic, s_ic = timed(lambda: coco_ic(xx, yy, sig, sig, eta=1e-6))
        fi = flops_ic(nn, r["Tx"], r["Ty"])
        if nn <= 4000:
            e, t_ex, s_ex = timed(lambda: coco_exact(xx, yy, sig, sig))
            print(f"{nn:6d}  {r['Tx']:3d} {r['Ty']:3d}  {flops_exact(nn):.2e}   {fi:.2e}   {t_ex:9.3f}  {100 * s_ex:4.0f}%   "
                  f"{1e3 * t_ic:7.2f}  {100 * s_ic:4.0f}%   {e['coco']:.6f}  {r['coco']:.6f}")
        else:                                     # exact COCO is infeasible here (n x n matrices)
            print(f"{nn:6d}  {r['Tx']:3d} {r['Ty']:3d}      -        {fi:.2e}         -        -     "
                  f"{1e3 * t_ic:7.2f}  {100 * s_ic:4.0f}%       -     {r['coco']:.6f}")

    # ------------------------------------------------------------------
    # Section 2.2: regularised kernel CCA, equation (8), for several kappa
    # ------------------------------------------------------------------
    print("\nkernel CCA (eq. 8):")
    print(" kappa     n*lambda   corr(f(x),g(y))   corr(f(x),x^2)   corr(g(y),y^2)")
    kc = {}
    for kappa in [1e-3, 1e-1, 1.0, 10.0]:
        res = kcca(x, y, sig, sig, kappa)
        res["s"] = fix_sign(res["f"](np.array([1.0]))[0], res["f"](np.array([0.0]))[0])
        fx, gy = res["s"] * res["f"](x), res["s"] * res["g"](y)
        kc[kappa] = res
        print(f" {kappa:6.0e}   {res['rho']:.6f}   {corr(fx, gy):+.4f}           "
              f"{corr(fx, x**2):+.4f}          {corr(gy, y**2):+.4f}")
    print(f" corr(x^2, -y^2) = {corr(x**2, -y**2):.4f}")

    # Figure 2.2 (figs/kcca.pdf): kernel CCA against COCO. Each function is
    # standardised over the sample, since canonical functions are only defined up
    # to shift and scale.
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.2), constrained_layout=True)
    for kappa, colour in zip([1e-3, 1e-1, 1.0, 10.0], RAMP):
        r = kc[kappa]
        # Bind r as a default argument, so each function keeps its own kappa.
        fs = standardise(lambda q, r=r: r["s"] * r["f"](q), x)
        gs = standardise(lambda q, r=r: r["s"] * r["g"](q), y)
        axs[0, 0].plot(grid, fs(grid), color=colour, label=f"KCCA, $\\kappa={kappa:g}$")
        axs[0, 1].plot(grid, gs(grid), color=colour, label=f"KCCA, $\\kappa={kappa:g}$")
    fco = standardise(lambda q: sx * ic["f"](q), x)
    gco = standardise(lambda q: sx * ic["g"](q), y)
    axs[0, 0].plot(grid, fco(grid), "--", color=ORANGE, lw=1.6, label="COCO")
    axs[0, 1].plot(grid, gco(grid), "--", color=ORANGE, lw=1.6, label="COCO")
    axs[0, 0].set_xlabel("$x$"); axs[0, 0].set_ylabel("$f(x)$, standardised")
    axs[0, 0].set_title("(a) canonical function $f$")
    axs[0, 1].set_xlabel("$y$"); axs[0, 1].set_ylabel("$g(y)$, standardised")
    axs[0, 1].set_title("(b) canonical function $g$")
    axs[0, 0].legend(frameon=False, loc="upper center", fontsize=7.5)
    # (c) mapped sample for kernel CCA with kappa = 1; (d) the same for COCO.
    r = kc[1.0]
    fk, gk = r["s"] * r["f"](x), r["s"] * r["g"](y)
    ax = axs[1, 0]
    ax.plot((fk - fk.mean()) / fk.std(), (gk - gk.mean()) / gk.std(), ".", ms=2.5, color=RAMP[2])
    ax.set_xlabel("$f(x_i)$, standardised"); ax.set_ylabel("$g(y_i)$, standardised")
    ax.set_title(f"(c) KCCA, $\\kappa=1$: $\\mathrm{{corr}}={corr(fk, gk):.3f}$")
    ax = axs[1, 1]
    ax.plot(fco(x), gco(y), ".", ms=2.5, color=ORANGE)
    ax.set_xlabel("$f(x_i)$, standardised"); ax.set_ylabel("$g(y_i)$, standardised")
    ax.set_title(f"(d) COCO: $\\mathrm{{corr}}={corr(fx_ic, gy_ic):.3f}$")
    lim = (-2.3, 2.3)
    for ax in axs[1]:
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    fig.savefig(os.path.join(FIGDIR, "kcca.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()

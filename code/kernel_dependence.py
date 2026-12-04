"""
COMP0083 kernel coursework, Section 2.

  * COCO computed exactly (dense n x n Gram matrices)
  * COCO approximated with incomplete Cholesky (partial Gram-Schmidt in
    feature space, Shawe-Taylor & Cristianini, Sec. 5.2, Code Fragment 5.4)
  * regularised kernel CCA, eq. (8) of the coursework

Run:  python kernel_dependence.py      (writes figures to ../figs)
"""

import os
import time

import numpy as np
import scipy.linalg as sla
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")

# colours: blue for COCO, orange for COCO in comparisons, and a one-hue blue ramp
# (light -> dark) for increasing kappa
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


# ----------------------------------------------------------------------------
# data and kernel
# ----------------------------------------------------------------------------

def make_data(n, noise_sd=0.01, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 2 * np.pi, n)
    x = np.sin(t) + noise_sd * rng.standard_normal(n)
    y = np.cos(t) + noise_sd * rng.standard_normal(n)
    return x, y


def gauss_kernel(a, b, sigma):
    """Gaussian (exponentiated quadratic) kernel for 1-d inputs,
    k(a_i, b_j) = exp(-(a_i - b_j)^2 / (2 sigma^2))."""
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(1, -1)
    return np.exp(-((a - b) ** 2) / (2.0 * sigma ** 2))


def centre_gram(K):
    """HKH, done by removing row/column means (O(n^2), no n^3 products)."""
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()


# ----------------------------------------------------------------------------
# incomplete Cholesky (Code Fragment 5.4), kernel columns computed on demand
# ----------------------------------------------------------------------------

def incomplete_cholesky(x, sigma, eta, max_rank=None):
    """
    Returns R (T x n), the pivot indices I and the nu_j.

    Column i of R holds the coordinates of the projection of phi(x_i) onto
    span{phi(x_j) : j in I}, in the orthonormal basis q_1..q_T produced by
    Gram-Schmidt, so that  K ~= R^T R.  We stop when the largest residual
    squared norm d_i = ||(I - P) phi(x_i)||^2 drops to eta or below.
    Only T columns of K are ever evaluated.
    """
    n = len(x)
    if max_rank is None:
        max_rank = n
    d = np.ones(n)                 # diag of K; k(x, x) = 1 for the Gaussian kernel
    R = np.zeros((min(32, max_rank), n))   # grown when needed, so memory stays O(nT)
    piv, nu = [], []
    j = 0
    while j < max_rank:
        i_j = int(np.argmax(d))
        a = d[i_j]
        if a <= eta:
            break
        if j == R.shape[0]:
            R = np.vstack([R, np.zeros((min(R.shape[0], max_rank - j), n))])
        nu_j = np.sqrt(a)
        k_col = gauss_kernel(x, x[i_j], sigma).ravel()          # n kernel evals
        R[j, :] = (k_col - R[:j, :].T @ R[:j, i_j]) / nu_j      # ~2jn flops
        d = d - R[j, :] ** 2
        d[i_j] = 0.0               # exact zero for the pivot (avoids round-off)
        piv.append(i_j)
        nu.append(nu_j)
        j += 1
    return R[:j, :], np.array(piv), np.array(nu)


def ic_features(x_new, x_train, R, piv, nu, sigma):
    """
    New coordinates r(x) = Q^T phi(x) for test points (the book's recursion
    for a new example). Cost per point: T kernel evaluations + O(T^2) flops.
    """
    T = R.shape[0]
    k_piv = gauss_kernel(x_train[piv], x_new, sigma)            # T x m
    r = np.zeros((T, len(np.atleast_1d(x_new))))
    for j in range(T):
        r[j] = (k_piv[j] - R[:j, piv[j]] @ r[:j]) / nu[j]
    return r


# ----------------------------------------------------------------------------
# COCO
# ----------------------------------------------------------------------------

def coco_ic(x, y, sigma_x, sigma_y, eta=1e-6):
    """
    Low-rank COCO.  With X_hat = Q_x R_x and Y_hat = Q_y R_y,
        C_hat = (1/n) Q_x (R_x H)(R_y H)^T Q_y^T
    and f = Q_x a, g = Q_y b with ||f|| = ||a||, ||g|| = ||b||, so COCO is the
    top singular value of the T_x x T_y matrix (1/n) R_x H H R_y^T.
    """
    n = len(x)
    Rx, Ix, nux = incomplete_cholesky(x, sigma_x, eta)
    Ry, Iy, nuy = incomplete_cholesky(y, sigma_y, eta)
    Rxc = Rx - Rx.mean(1, keepdims=True)                         # R_x H
    Ryc = Ry - Ry.mean(1, keepdims=True)                         # R_y H
    C = Rxc @ Ryc.T / n                                          # T_x x T_y
    U, s, Vt = np.linalg.svd(C)
    a, b = U[:, 0], Vt[0, :]

    def f(xq):
        return a @ ic_features(xq, x, Rx, Ix, nux, sigma_x)

    def g(yq):
        return b @ ic_features(yq, y, Ry, Iy, nuy, sigma_y)

    return dict(coco=s[0], sv=s, a=a, b=b, f=f, g=g, Tx=len(Ix), Ty=len(Iy),
                Rx=Rx, Ry=Ry, Ix=Ix, Iy=Iy)


def coco_exact(x, y, sigma_x, sigma_y):
    """
    Exact COCO from the n x n Gram matrices.  The largest generalised
    eigenvalue gamma of the COCO problem satisfies n^2 gamma^2 = lambda_max(Lt Kt),
    with alpha an eigenvector of Lt Kt and beta = Kt alpha / (n gamma).
    """
    n = len(x)
    Kt = centre_gram(gauss_kernel(x, x, sigma_x))
    Lt = centre_gram(gauss_kernel(y, y, sigma_y))
    w, V = np.linalg.eig(Lt @ Kt)
    i = np.argmax(w.real)
    gamma = np.sqrt(w[i].real) / n
    alpha = V[:, i].real
    alpha /= np.sqrt(alpha @ Kt @ alpha)                         # ||f||_F = 1
    beta = Kt @ alpha / (n * gamma)

    def f(xq):
        Kq = gauss_kernel(x, xq, sigma_x)                         # n x m
        return alpha @ (Kq - Kq.mean(0, keepdims=True))          # sum_i alpha_i [k(x_i,.) - mean_j k(x_j,.)]

    def g(yq):
        Lq = gauss_kernel(y, yq, sigma_y)
        return beta @ (Lq - Lq.mean(0, keepdims=True))

    return dict(coco=gamma, alpha=alpha, beta=beta, f=f, g=g, Kt=Kt, Lt=Lt)


# ----------------------------------------------------------------------------
# kernel CCA, eq. (8)
# ----------------------------------------------------------------------------

def kcca(x, y, sigma_x, sigma_y, kappa, jitter=1e-10):
    """
    Solve  [0, Kt Lt/n; Lt Kt/n, 0] [a; b] = lam [Kt^2 + kappa Kt, 0; 0, Lt^2 + kappa Lt] [a; b].
    The right-hand matrix V is singular along the constant vectors (Kt 1 = 0) and,
    for a Gaussian kernel, numerically singular in many other directions, so a tiny
    multiple of the identity is added to make it positive definite for eigh.
    This cannot create a spurious top solution: adding eps*I to V can only lower
    each positive Rayleigh quotient a'Ua / a'Va, and on the null space of V
    (alpha, beta in span(1)) U vanishes.
    Returns the top eigenpair, with rho = n * lam the regularised canonical
    correlation.
    """
    n = len(x)
    Kt = centre_gram(gauss_kernel(x, x, sigma_x))
    Lt = centre_gram(gauss_kernel(y, y, sigma_y))
    Z = np.zeros((n, n))
    U = np.block([[Z, Kt @ Lt / n], [Lt @ Kt / n, Z]])
    V = np.block([[Kt @ Kt + kappa * Kt, Z], [Z, Lt @ Lt + kappa * Lt]])
    U = 0.5 * (U + U.T)
    V = 0.5 * (V + V.T) + jitter * np.trace(V) / (2 * n) * np.eye(2 * n)
    lam, W = sla.eigh(U, V, subset_by_index=[2 * n - 1, 2 * n - 1])
    alpha, beta = W[:n, 0], W[n:, 0]

    def f(xq):
        Kq = gauss_kernel(x, xq, sigma_x)
        return alpha @ (Kq - Kq.mean(0, keepdims=True))

    def g(yq):
        Lq = gauss_kernel(y, yq, sigma_y)
        return beta @ (Lq - Lq.mean(0, keepdims=True))

    return dict(lam=lam[0], rho=n * lam[0], alpha=alpha, beta=beta, f=f, g=g,
                Kt=Kt, Lt=Lt)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def corr(u, v):
    return float(np.corrcoef(u, v)[0, 1])


def fix_sign(f_vals_at_edge, f_vals_at_zero):
    """+1 if f is larger at the edge than in the middle (U shape), else -1."""
    return 1.0 if f_vals_at_edge > f_vals_at_zero else -1.0


def flops_exact(n):
    # Lt Kt product: 2n^3 ; QR algorithm, eigenvalues only: ~10 n^3
    # (about 25 n^3 instead if the vectors are also computed, as np.linalg.eig does)
    return 2 * n ** 3 + 10 * n ** 3


def flops_ic(n, Tx, Ty):
    return n * Tx ** 2 + n * Ty ** 2 + 2 * n * (Tx + Ty) + 2 * n * Tx * Ty \
        + 4 * Tx * Ty * min(Tx, Ty)


# ----------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------

def main():
    os.makedirs(FIGDIR, exist_ok=True)
    # figures are drawn at the printed text width (6.3 in), so 9 pt here is 9 pt on the page
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.8, "lines.linewidth": 1.6})

    n = 500
    sig = 0.5
    x, y = make_data(n, seed=1)
    grid = np.linspace(-1.1, 1.1, 400)
    print(f"n = {n}, sigma = {sig}, raw corr(x, y) = {corr(x, y):+.3f}")
    iu = np.triu_indices(n, 1)
    print("median |x_i - x_j| = %.2f, median |y_i - y_j| = %.2f"
          % (np.median(np.abs(x[:, None] - x[None, :])[iu]), np.median(np.abs(y[:, None] - y[None, :])[iu])))

    # --- Section 2.1: COCO, incomplete Cholesky and exact
    ex = coco_exact(x, y, sig, sig)
    ic = coco_ic(x, y, sig, sig, eta=1e-6)
    sx = fix_sign(ic["f"](np.array([1.0]))[0], ic["f"](np.array([0.0]))[0])
    sx_e = fix_sign(ex["f"](np.array([1.0]))[0], ex["f"](np.array([0.0]))[0])
    fx_ic, gy_ic = sx * ic["f"](x), sx * ic["g"](y)
    print(f"\nexact COCO = {ex['coco']:.6f}")
    print(f"IC COCO    = {ic['coco']:.6f}  (T_x = {ic['Tx']}, T_y = {ic['Ty']}, eta = 1e-6)")
    print(f"COCO - COCO_IC = {ex['coco'] - ic['coco']:.2e}")
    print(f"max |f_IC - f_exact| on grid = {np.max(np.abs(sx * ic['f'](grid) - sx_e * ex['f'](grid))):.2e}")
    print(f"max |g_IC - g_exact| on grid = {np.max(np.abs(sx * ic['g'](grid) - sx_e * ex['g'](grid))):.2e}")
    print(f"corr(f(x), g(y)) = {corr(fx_ic, gy_ic):+.4f}")
    print(f"corr(f(x), x^2) = {corr(fx_ic, x**2):+.4f}, corr(g(y), y^2) = {corr(gy_ic, y**2):+.4f}")

    # figure: data, witnesses and mapped sample (2 x 2)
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

    # --- Section 2.1: cost, operation counts and timings
    print("\n   n   T_x T_y   flops exact    flops IC     t_exact(s)  t_IC(s)   COCO_ex    COCO_IC")
    for nn in [250, 500, 1000, 2000, 4000]:
        xx, yy = make_data(nn, seed=2)
        t_ex, t_ic = np.inf, np.inf
        for rep in range(3):                     # best of 3 runs, to reduce timing noise
            t0 = time.perf_counter(); e = coco_exact(xx, yy, sig, sig); t1 = time.perf_counter()
            r = coco_ic(xx, yy, sig, sig, eta=1e-6); t2 = time.perf_counter()
            t_ex, t_ic = min(t_ex, t1 - t0), min(t_ic, t2 - t1)
        fe, fi = flops_exact(nn), flops_ic(nn, r["Tx"], r["Ty"])
        print(f"{nn:5d}  {r['Tx']:3d} {r['Ty']:3d}   {fe:.2e}     {fi:.2e}     {t_ex:8.3f}   {t_ic:7.4f}   {e['coco']:.6f}  {r['coco']:.6f}")

    # --- Section 2.2: kernel CCA, eq. (8)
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

    # figure: KCCA vs COCO (each function standardised over the sample, since
    # canonical functions are only defined up to shift and scale)
    def std_fn(fun, sample):
        v = fun(sample)
        mu, sd = v.mean(), v.std()
        return lambda q: (fun(q) - mu) / sd

    fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.2), constrained_layout=True)
    for kappa, c in zip([1e-3, 1e-1, 1.0, 10.0], RAMP):
        r = kc[kappa]
        fs = std_fn(lambda q: r["s"] * r["f"](q), x)
        gs = std_fn(lambda q: r["s"] * r["g"](q), y)
        axs[0, 0].plot(grid, fs(grid), color=c, label=f"KCCA, $\\kappa={kappa:g}$")
        axs[0, 1].plot(grid, gs(grid), color=c, label=f"KCCA, $\\kappa={kappa:g}$")
    fco = std_fn(lambda q: sx * ic["f"](q), x)
    gco = std_fn(lambda q: sx * ic["g"](q), y)
    axs[0, 0].plot(grid, fco(grid), "--", color=ORANGE, lw=1.6, label="COCO")
    axs[0, 1].plot(grid, gco(grid), "--", color=ORANGE, lw=1.6, label="COCO")
    axs[0, 0].set_xlabel("$x$"); axs[0, 0].set_ylabel("$f(x)$, standardised")
    axs[0, 0].set_title("(a) canonical function $f$")
    axs[0, 1].set_xlabel("$y$"); axs[0, 1].set_ylabel("$g(y)$, standardised")
    axs[0, 1].set_title("(b) canonical function $g$")
    axs[0, 0].legend(frameon=False, loc="upper center", fontsize=7.5)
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

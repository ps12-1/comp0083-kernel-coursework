"""
Numerical checks of every derivation used in the solutions (Sections 1 and 2).
Each check prints PASS/FAIL with the size of the discrepancy.

Run:  python checks.py
"""

import numpy as np
import scipy.linalg as sla

from kernel_dependence import (make_data, gauss_kernel, centre_gram, incomplete_cholesky,
                               ic_features, coco_ic, coco_exact, kcca, kcca_whitened, corr)

results = []


def check(name, err, tol):
    ok = bool(err <= tol)
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<72s} err = {err:.2e}")


rng = np.random.default_rng(123)

# ---------------------------------------------------------------- Section 1.1
x, xp = rng.standard_normal(2), rng.standard_normal(2)
phi3 = lambda v: np.array([v[0], v[1], v[0] ** 2 + v[1] ** 2])
check("1.1  <phi(x),phi(x')> = x'x + |x|^2 |x'|^2",
      abs(phi3(x) @ phi3(xp) - (x @ xp + (x @ x) * (xp @ xp))), 1e-12)
r2 = np.sqrt(2)
psi = lambda v: np.array([1, r2 * v[0], r2 * v[1], v[0] ** 2, v[1] ** 2, r2 * v[0] * v[1]])
check("1.1  (x'x + 1)^2 has features [1, r2 x1, r2 x2, x1^2, x2^2, r2 x1 x2]",
      abs(psi(x) @ psi(xp) - (x @ xp + 1) ** 2), 1e-12)
c = 20.0
w = np.array([-c, 0, 0, 1, 1, 0])
check("1.1  f(.) = [-c,0,0,1,1,0] gives f(x) = x1^2 + x2^2 - c",
      abs(w @ psi(x) - (x @ x - c)), 1e-12)

# ---------------------------------------------------------------- Section 1.2
for m, r in [(8, 8), (8, 5)]:
    A = rng.standard_normal((m, r))
    K = A @ A.T                                   # PSD, rank r
    lam, U = np.linalg.eigh(K)
    lam, U = lam[::-1], U[:, ::-1]
    lam = np.clip(lam, 0, None)
    Phi = np.sqrt(lam)[:, None] * U.T             # column i = phi(x_i)
    check(f"1.2  Lambda^1/2 U^T reproduces K (m={m}, rank {r})", np.abs(Phi.T @ Phi - K).max(), 1e-10)
    Phi_r = Phi[:r]                               # drop zero-eigenvalue coordinates
    check(f"1.2  keeping only the first r = {r} coordinates still reproduces K",
          np.abs(Phi_r.T @ Phi_r - K).max(), 1e-10)

m = 8
A = rng.standard_normal((m, m)); K = A @ A.T
lam, U = np.linalg.eigh(K); lam, U = lam[::-1], U[:, ::-1]
mu, E = lam / m, np.sqrt(m) * U                   # eigenpairs w.r.t. uniform measure p = 1/m
check("1.2  uniform measure: sum_j k(x_i,x_j) e(x_j)/m = mu e(x_i)",
      np.abs(K @ E / m - E * mu).max(), 1e-10)
check("1.2  uniform measure: sqrt(mu_l) e_l(x_i) = sqrt(lam_l) u_li",
      np.abs(np.sqrt(mu) * E - np.sqrt(lam) * U).max(), 1e-10)
Phi = np.sqrt(lam)[:, None] * U.T
fvals = K @ rng.standard_normal(m)                # a function in the RKHS
fhat = U.T @ fvals
w_min = np.linalg.lstsq(Phi.T, fvals, rcond=None)[0]
check("1.2  ||f||^2 = sum_l fhat_l^2 / lam_l  (= ||w||^2)",
      abs(w_min @ w_min - np.sum(fhat ** 2 / lam)) / (w_min @ w_min), 1e-8)
check("1.2  w_l = fhat_l / sqrt(lam_l)", np.abs(w_min - fhat / np.sqrt(lam)).max(), 1e-8)
Rc = np.linalg.cholesky(K).T                      # K = Rc^T Rc
O = Rc @ np.linalg.inv(Phi)
check("1.2  Cholesky factor = O * Phi with O orthogonal", np.abs(O.T @ O - np.eye(m)).max(), 1e-8)

# ---------------------------------------------------------------- Section 2.1
n, sig = 60, 0.15                                 # small, well-conditioned case
x, y = make_data(n, seed=5)
K = gauss_kernel(x, x, sig); L = gauss_kernel(y, y, sig)
H = np.eye(n) - np.ones((n, n)) / n
Kt, Lt = H @ K @ H, H @ L @ H
check("2.1  centre_gram(K) = HKH", np.abs(centre_gram(K) - Kt).max(), 1e-12)
ex = coco_exact(x, y, sig, sig)
# explicit features from a full Cholesky factor: X = Rk (n x n), Y = Rl
Rk = np.linalg.cholesky(K + 1e-12 * np.eye(n)).T
Rl = np.linalg.cholesky(L + 1e-12 * np.eye(n)).T
C_feat = Rk @ H @ Rl.T / n                        # feature covariance (1/n) X H Y^T
check("2.1  (*) COCO = (1/n) lam_max(Lt Kt)^1/2 = sigma_max(feature covariance)",
      abs(ex["coco"] - np.linalg.norm(C_feat, 2)), 1e-8)
# COCO GEVP restricted to the ranges of Kt and Lt
wk, Vk = np.linalg.eigh(Kt); Vk = Vk[:, wk > 1e-10 * wk.max()]
wl, Vl = np.linalg.eigh(Lt); Vl = Vl[:, wl > 1e-10 * wl.max()]
Bm = sla.block_diag(Vk, Vl)
Z = np.zeros((n, n))
Ug = np.block([[Z, Kt @ Lt / n], [Lt @ Kt / n, Z]])
Vg = sla.block_diag(Kt, Lt)
ev = sla.eigh(Bm.T @ Ug @ Bm, Bm.T @ Vg @ Bm, eigvals_only=True)
check("2.1  largest eigenvalue of the COCO GEVP equals (*)", abs(ev.max() - ex["coco"]), 1e-8)
check("2.1  eigenvalues of the COCO GEVP come in +-gamma pairs",
      np.abs(np.sort(ev) + np.sort(ev)[::-1]).max(), 1e-8)
a_, b_ = ex["alpha"], ex["beta"]
check("2.1  exact witness: alpha'Kt alpha = 1 and beta'Lt beta = 1",
      max(abs(a_ @ Kt @ a_ - 1), abs(b_ @ Lt @ b_ - 1)), 1e-8)
g_ = ex["coco"]
check("2.1  exact witness satisfies both GEVP equations",
      max(np.abs(Kt @ Lt @ b_ / n - g_ * Kt @ a_).max(), np.abs(Lt @ Kt @ a_ / n - g_ * Lt @ b_).max()), 1e-8)
fx = ex["f"](x)
check("2.1  (Kt alpha)_i = f(x_i) - mean_j f(x_j)", np.abs(Kt @ a_ - (fx - fx.mean())).max(), 1e-10)
check("2.1  (1/n) alpha'Kt Lt beta = sample covariance of f(x_i), g(y_i)",
      abs(a_ @ Kt @ Lt @ b_ / n - np.mean((fx - fx.mean()) * (ex["g"](y) - ex["g"](y).mean()))), 1e-10)

# incomplete Cholesky properties (n = 500, sigma = 0.5, the setting of the experiments)
n, sig = 500, 0.5
x, y = make_data(n, seed=1)
K = gauss_kernel(x, x, sig)
for eta in [1e-2, 1e-6]:
    R, piv, nu = incomplete_cholesky(x, sig, eta)
    D = K - R.T @ R
    check(f"2.1  IC (eta={eta:g}): residuals d_i = K_ii - ||r_i||^2 <= eta", max(np.diag(D).max() - eta, 0), 1e-12)
    check(f"2.1  IC (eta={eta:g}): K - R'R is PSD (min eigenvalue >= 0)", max(-np.linalg.eigvalsh(D).min(), 0), 1e-9)
    RI = R[:, piv]
    check(f"2.1  IC (eta={eta:g}): pivot block R_I upper triangular, diag = nu",
          max(np.abs(np.tril(RI, -1)).max(), np.abs(np.diag(RI) - nu).max()), 1e-12)
    check(f"2.1  IC (eta={eta:g}): new-point recursion reproduces the columns of R",
          np.abs(ic_features(x, x, R, piv, nu, sig) - R).max(), 1e-10)
    xn = np.linspace(-1.2, 1.2, 50)
    rn = ic_features(xn, x, R, piv, nu, sig)
    check(f"2.1  IC (eta={eta:g}): r(x_pivot)'r(x) = k(x_pivot, x) for new x",
          np.abs(R[:, piv].T @ rn - gauss_kernel(x[piv], xn, sig)).max(), 1e-10)

y = make_data(n, seed=1)[1]
ic = coco_ic(x, y, sig, sig, eta=1e-6)
Rx, Ry = ic["Rx"], ic["Ry"]
Rxc, Ryc = Rx - Rx.mean(1, keepdims=True), Ry - Ry.mean(1, keepdims=True)
Ct = Rxc @ Ryc.T / n
Tx, Ty = Ct.shape
Mred = np.block([[np.zeros((Tx, Tx)), Ct], [Ct.T, np.zeros((Ty, Ty))]])
evr = np.sort(np.linalg.eigvalsh(Mred))
sv = np.linalg.svd(Ct, compute_uv=False)
check("2.1  reduced problem: eigenvalues are +-sigma_k(C~) (plus |Tx-Ty| zeros)",
      np.abs(evr - np.sort(np.r_[sv, -sv, np.zeros(abs(Tx - Ty))])).max(), 1e-12)
a = ic["a"]
coef = np.linalg.lstsq(Rxc, a, rcond=None)[0]
check("2.1  a lies in the column space of R_x H", np.abs(Rxc @ coef - a).max(), 1e-8)
Kh, Lh = centre_gram(Rx.T @ Rx), centre_gram(Ry.T @ Ry)
coco_hat = np.sqrt(np.max(np.linalg.eigvals(Lh @ Kh).real)) / n
check("2.1  COCO_IC = exact COCO computed with K, L replaced by R'R", abs(coco_hat - ic["coco"]), 1e-9)
xn = np.linspace(-1.1, 1.1, 101)
cvec = np.linalg.solve(Rx[:, ic["Ix"]], a)
check("2.1  f(x) = a'r(x) = sum_{j in I} c_j k(x_j, x) with c = R_I^{-1} a",
      np.abs(ic["f"](xn) - cvec @ gauss_kernel(x[ic["Ix"]], xn, sig)).max(), 1e-10)
check("2.1  ||f||_F = ||a|| = 1 (via c' K_II c)",
      abs(cvec @ gauss_kernel(x[ic["Ix"]], x[ic["Ix"]], sig) @ cvec - 1), 1e-8)

worst_bound, worst_order = -np.inf, -np.inf
for seed in range(5):
    xs, ys = make_data(300, seed=100 + seed)
    e = coco_exact(xs, ys, sig, sig)["coco"]
    for eta in [1e-1, 1e-2, 1e-3, 1e-4, 1e-6]:
        r = coco_ic(xs, ys, sig, sig, eta=eta)["coco"]
        worst_order = max(worst_order, r - e)                   # must be <= 0
        worst_bound = max(worst_bound, (e - r) - 2 * np.sqrt(eta))  # must be <= 0
check("2.1  0 <= COCO - COCO_IC (5 samples x 5 thresholds)", max(worst_order, 0), 1e-10)
check("2.1  COCO - COCO_IC <= sqrt(eta_x) + sqrt(eta_y)", max(worst_bound, 0), 0)

# ---------------------------------------------------------------- Section 2.2
x, y = make_data(500, seed=1)
r = kcca(x, y, sig, sig, 1.0)
Kt, Lt, al, be = r["Kt"], r["Lt"], r["alpha"], r["beta"]
fx, gy = r["f"](x), r["g"](y)
check("2.2  var(f(x)) = (1/n) alpha'Kt^2 alpha  (1/n normalisation)",
      abs(np.var(fx) - al @ Kt @ Kt @ al / 500) / np.var(fx), 1e-8)
for kappa in [1e-3, 1e-1, 1.0, 10.0]:
    r = kcca(x, y, sig, sig, kappa)
    Kt, Lt, al, be, lam = r["Kt"], r["Lt"], r["alpha"], r["beta"], r["lam"]
    Sx = Kt @ np.linalg.inv(Kt + kappa * np.eye(500))
    Sy = Lt @ np.linalg.inv(Lt + kappa * np.eye(500))
    ev_s = np.sqrt(np.max(np.linalg.eigvals(Sx @ Sy).real))
    check(f"2.2  kappa={kappa:g}: n*lam from (8) = sigma_max(Sx^1/2 Sy^1/2) (no jitter)",
          abs(r["rho"] - kcca_whitened(Kt, Lt, kappa)), 1e-6)
    check(f"2.2  kappa={kappa:g}: n*lam = sqrt(lam_max(Sx Sy))", abs(r["rho"] - ev_s), 1e-6)
    Vx, Vy = Kt @ Kt + kappa * Kt, Lt @ Lt + kappa * Lt
    s_ = np.sqrt(500 / (al @ Vx @ al))
    al_n, be_n = s_ * al, s_ * be
    check(f"2.2  kappa={kappa:g}: scaling alpha'V_x alpha = n gives beta'V_y beta = n",
          abs(be_n @ Vy @ be_n - 500) / 500, 1e-6)
    check(f"2.2  kappa={kappa:g}: objective (1/n) alpha'Kt Lt beta = n*lam",
          abs(al_n @ Kt @ Lt @ be_n / 500 - r["rho"]), 1e-6)
    krr = np.linalg.solve(Kt + kappa * np.eye(500), Lt @ be)
    cosang = abs(krr @ al) / (np.linalg.norm(krr) * np.linalg.norm(al))
    # compare as functions: f from alpha vs f from the ridge-regression coefficients
    f1, f2 = Kt @ al, Kt @ krr
    check(f"2.2  kappa={kappa:g}: alpha is proportional to (Kt + kappa I)^-1 Lt beta",
          1 - abs(corr(f1, f2)), 1e-6)

# unregularised, full-rank case
m, s_small = 15, 0.05
xs, ys = make_data(m, seed=3)
Ks, Ls = centre_gram(gauss_kernel(xs, xs, s_small)), centre_gram(gauss_kernel(ys, ys, s_small))
wv, Vh = np.linalg.eigh(np.eye(m) - np.ones((m, m)) / m)
B = sla.block_diag(Vh[:, wv > 0.5], Vh[:, wv > 0.5])
Z = np.zeros((m, m))
ev0 = m * sla.eigvals(B.T @ np.block([[Z, Ks @ Ls / m], [Ls @ Ks / m, Z]]) @ B,
                      B.T @ sla.block_diag(Ks @ Ks, Ls @ Ls) @ B).real
check("2.2  kappa=0, full rank: every n*lambda = +-1", np.abs(np.abs(ev0) - 1).max(), 1e-6)
check("2.2  kappa=0: 14 eigenvalues +1 and 14 eigenvalues -1",
      abs((ev0 > 0).sum() - (m - 1)) + abs((ev0 < 0).sum() - (m - 1)), 0)
beta = rng.standard_normal(m)
alpha = np.linalg.lstsq(Ks, Ls @ beta, rcond=None)[0]
check("2.2  kappa=0: any beta, alpha = Kt^-1 Lt beta gives correlation 1",
      1 - corr(Ks @ alpha, Ls @ beta), 1e-8)

# large kappa limit
e = coco_exact(x, y, sig, sig)["coco"]
r = kcca(x, y, sig, sig, 1e6)
check("2.2  kappa -> infinity: kappa*lambda -> COCO (kappa = 1e6)", abs(1e6 * r["lam"] / e - 1), 1e-3)

# symmetry argument
xg = np.linspace(-2, 2, 7)
aa = rng.standard_normal(7)
Kpp = gauss_kernel(xg, xg, sig); Kpm = gauss_kernel(xg, -xg, sig)
inner = 0.25 * aa @ (Kpp + Kpm - Kpm.T - Kpp) @ aa  # <f_even, f_odd> for f = sum a_i k(., x_i)
check("2.1  Gaussian RKHS: <f_even, f_odd> = 0", abs(inner), 1e-12)
xb, yb = make_data(400000, seed=9)
check("2.1  odd f: cov(x, g(y)) ~ 0 for even g (n = 4e5, Monte Carlo)", abs(np.cov(xb, yb ** 2)[0, 1]), 3e-3)
check("2.1  odd g: cov(f(x), y) ~ 0 for even f (n = 4e5, Monte Carlo)", abs(np.cov(xb ** 2, yb)[0, 1]), 3e-3)

print(f"\n{sum(results)}/{len(results)} checks passed")

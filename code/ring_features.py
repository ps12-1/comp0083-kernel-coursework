"""
Section 1.1 illustration. The ring data of Figure 1 in the coursework is not supplied,
so this script simulates data that looks like it (a blob inside a ring) and plots it in
the input space and in the feature space (x1^2, x2^2).
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(FIGDIR, exist_ok=True)
BLUE, ORANGE = "#257de0", "#f47230"
rng = np.random.default_rng(0)

n = 200
inner = rng.normal(0.0, 1.0, size=(n, 2))
theta = rng.uniform(0, 2 * np.pi, n)
rad = rng.uniform(6.5, 9.0, n)
outer = np.c_[rad * np.cos(theta), rad * np.sin(theta)] + rng.normal(0, 0.4, size=(n, 2))

c = 20.0          # threshold on x1^2 + x2^2 (radius about 4.5)
r_in = np.sqrt((inner ** 2).sum(1)).max()
r_out = np.sqrt((outer ** 2).sum(1)).min()
print(f"max inner radius {r_in:.2f}, min outer radius {r_out:.2f}")
print("training errors:",
      int(((inner ** 2).sum(1) >= c).sum() + ((outer ** 2).sum(1) <= c).sum()))

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), constrained_layout=True)
ax = axs[0]
ax.plot(outer[:, 0], outer[:, 1], "o", mfc="none", ms=3.5, mew=0.8, color=BLUE, label="ring class (circles)")
ax.plot(inner[:, 0], inner[:, 1], "+", ms=4.5, mew=0.9, color=ORANGE, label="centre class (crosses)")
tt = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.sqrt(c) * np.cos(tt), np.sqrt(c) * np.sin(tt), "k--", lw=1.1, label="$x_1^2+x_2^2=20$")
ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_xlim(-11, 11); ax.set_ylim(-11, 11)
ax.set_title("(a) input space")

ax = axs[1]
ax.plot(outer[:, 0] ** 2, outer[:, 1] ** 2, "o", mfc="none", ms=3.5, mew=0.8, color=BLUE, label="ring class (circles)")
ax.plot(inner[:, 0] ** 2, inner[:, 1] ** 2, "+", ms=4.5, mew=0.9, color=ORANGE, label="centre class (crosses)")
u = np.linspace(0, c, 50)
ax.plot(u, c - u, "k--", lw=1.1, label="$\\phi_1+\\phi_2=20$")
ax.set_xlabel("$\\phi_1 = x_1^2$"); ax.set_ylabel("$\\phi_2 = x_2^2$")
ax.set_title("(b) feature space $(x_1^2, x_2^2)$")
ax.set_xlim(-2, 90); ax.set_ylim(-2, 90)
ax.legend(frameon=False, loc="upper right")
fig.savefig(os.path.join(FIGDIR, "ring_features.pdf"))

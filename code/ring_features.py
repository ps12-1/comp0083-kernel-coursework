"""
COMP0083 kernel coursework, Section 1.1: Figure 1.1 of the write-up.

The coursework shows the ring dataset only as a picture (Figure 1), so this script
draws a SIMULATED sample that looks like it: a cluster of "crosses" around the
origin and a ring of "circles" around them. It is an illustration of the solution
only; the solution itself relies only on what Figure 1 shows (crosses within a
distance of roughly 3.5 of the origin, circles at distances of roughly 6 or more).

The sample is plotted
  (a) in the input space (x1, x2), with the decision boundary x1^2 + x2^2 = 20,
      a circle of radius sqrt(20) ~ 4.5, and
  (b) in the feature space phi(x) = [x1^2, x2^2], where the same classifier is
      the straight line phi1 + phi2 = 20.

Run from the repository root or from this folder:

    python code/ring_features.py

It prints the radii of the simulated sample and the number of training errors
of the classifier (0), and writes figs/ring_features.pdf.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # draw to files only; no display is needed
import matplotlib.pyplot as plt

# Figures are written to <repository>/figs, whatever the current working directory.
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
os.makedirs(FIGDIR, exist_ok=True)

# Same colours as the Section 2 figures: blue for the ring class, orange for the centre class.
BLUE, ORANGE = "#257de0", "#f47230"
rng = np.random.default_rng(0)  # fixed seed, so the figure is reproducible

# --- Simulated sample resembling Figure 1 of the coursework -----------------
n = 200
# Centre class (crosses): standard normal cluster around the origin.
inner = rng.normal(0.0, 1.0, size=(n, 2))
# Ring class (circles): uniform angle, radius between 6.5 and 9, plus a little noise.
theta = rng.uniform(0, 2 * np.pi, n)
rad = rng.uniform(6.5, 9.0, n)
outer = np.c_[rad * np.cos(theta), rad * np.sin(theta)] + rng.normal(0, 0.4, size=(n, 2))

# --- The linear classifier in the feature space ------------------------------
# f(x) = <[1, 1], phi(x)> = x1^2 + x2^2; predict "ring" if f(x) > c, "centre" if f(x) < c.
c = 20.0
r_in = np.sqrt((inner ** 2).sum(1)).max()       # largest distance of a cross from the origin
r_out = np.sqrt((outer ** 2).sum(1)).min()      # smallest distance of a circle from the origin
print(f"max inner radius {r_in:.2f}, min outer radius {r_out:.2f}")
print("training errors:",
      int(((inner ** 2).sum(1) >= c).sum() + ((outer ** 2).sum(1) <= c).sum()))

# --- Figure -------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), constrained_layout=True)

# (a) Input space: the classes cannot be separated by a line, but the circle
#     x1^2 + x2^2 = 20 separates them.
ax = axs[0]
ax.plot(outer[:, 0], outer[:, 1], "o", mfc="none", ms=3.5, mew=0.8, color=BLUE, label="ring class (circles)")
ax.plot(inner[:, 0], inner[:, 1], "+", ms=4.5, mew=0.9, color=ORANGE, label="centre class (crosses)")
tt = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.sqrt(c) * np.cos(tt), np.sqrt(c) * np.sin(tt), "k--", lw=1.1, label="$x_1^2+x_2^2=20$")
ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_xlim(-11, 11); ax.set_ylim(-11, 11)
ax.set_title("(a) input space (simulated sample)")

# (b) Feature space phi(x) = (x1^2, x2^2): the same classifier is the straight
#     line phi1 + phi2 = 20. The crosses map close to the origin, below the line.
ax = axs[1]
ax.plot(outer[:, 0] ** 2, outer[:, 1] ** 2, "o", mfc="none", ms=3.5, mew=0.8, color=BLUE, label="ring class (circles)")
ax.plot(inner[:, 0] ** 2, inner[:, 1] ** 2, "+", ms=4.5, mew=0.9, color=ORANGE, label="centre class (crosses)")
u = np.linspace(0, c, 50)
ax.plot(u, c - u, "k--", lw=1.1, label="$\\phi_1+\\phi_2=20$")
ax.set_xlabel("$\\phi_1 = x_1^2$"); ax.set_ylabel("$\\phi_2 = x_2^2$")
ax.set_title("(b) feature space $(x_1^2, x_2^2)$")
ax.set_xlim(-2, 90); ax.set_ylim(-2, 90)      # every simulated point has phi1, phi2 < 90
ax.legend(frameon=False, loc="upper right")
fig.savefig(os.path.join(FIGDIR, "ring_features.pdf"))
print("saved figs/ring_features.pdf")

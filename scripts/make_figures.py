"""Figures for the zero-point obstruction article, built from zero_point_results.json."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
import numpy as np
import matplotlib.ticker

RES = sys.argv[1] if len(sys.argv) > 1 else "zero_point_results.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
R = json.load(open(RES))

C = ["#257de0", "#f47230", "#00b894"]
MK = ["o", "s", "^"]
LS = ["-", "--", ":"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 5,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def tag(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


# ------------------------------------------------------------ corner ground values
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for i, eps in enumerate(("0.05", "0.2", "0.5")):
    rows = R["E1"][eps]
    nr = [r["Nr"] for r in rows]
    axs[0].loglog(nr, [r["ground"] for r in rows], LS[0], marker=MK[i], color=C[i],
                  label=rf"exact, $\varepsilon={eps}$")
    axs[0].loglog(nr, [r["bound"] for r in rows], LS[1], color=C[i], lw=1.1)
    axs[1].semilogx(nr, [r["ratio"] for r in rows], LS[i], marker=MK[i], color=C[i],
                    label=rf"$\varepsilon={eps}$")
axs[0].plot([], [], "k--", lw=1.1, label="comparison bound")
axs[0].set_xlabel(r"radial modes $N_r$")
axs[0].set_ylabel(r"ground value  [$\hbar/c_b$]")
axs[0].legend(loc="upper left")
axs[1].axhline(1, color=INK2, lw=0.8)
axs[1].set_xlabel(r"radial modes $N_r$")
axs[1].set_ylabel("exact / bound")
axs[1].set_ylim(0, 3.6)
axs[1].legend(loc="lower right")
tag(axs[0], "(a)")
tag(axs[1], "(b)")
fig.tight_layout()
fig.savefig(f"{OUT}/corner_ground_values.pdf")

# ------------------------------------------------------------ profile and clock bound
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for i, m in enumerate(("4", "8", "16")):
    d = R["E2"][m]
    g = np.array(d["ground"])
    axs[0].plot(d["v"], g / g[-1], LS[i], color=C[i], label=rf"$N_r={m}$")
    delta = 0.8 / (8 * int(m))
    axs[0].axvspan(1 - delta, 1, color=C[i], alpha=0.12, lw=0)
axs[0].set_xlabel(r"areal parameter $v$")
axs[0].set_ylabel(r"$g(v)/g(1)$")
axs[0].set_xlim(0.2, 1.0)
axs[0].set_ylim(0, 1.05)
axs[0].legend(loc="upper left")
for i, lg in enumerate(("10", "20", "35")):
    d = R["E4"][lg]
    axs[1].semilogx(d["lam_over_sqrt_bl"], d["log10_ratio"], LS[i], color=C[i],
                    label=rf"$b/\ell_{{\rm P}}=10^{{{lg}}}$")
axs[1].axhline(0, color=INK2, lw=0.8)
axs[1].set_ylim(-40, 40)
axs[1].set_xlabel(r"resolution length $\lambda/\sqrt{b\,\ell_{\rm P}}$")
axs[1].set_ylabel(r"$\log_{10}\,[\,t_{\rm lower}/((1-\varepsilon)b)\,]$")
axs[1].set_xticks([0.3, 0.5, 1, 2, 3])
axs[1].set_xticklabels(["0.3", "0.5", "1", "2", "3"])
axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[1].legend(loc="upper right")
tag(axs[0], "(a)")
tag(axs[1], "(b)")
fig.tight_layout()
fig.savefig(f"{OUT}/strip_and_clock_bound.pdf")

# ------------------------------------------------------------ block overlap
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for i, r in enumerate(("0.3", "0.7")):
    d = R["E6"][r]
    ax.plot(np.array(d["phi"]) / np.pi, d["fidelity"], LS[i], color=C[i], label=rf"$r={r}$")
ax.set_xlabel(r"rotation angle $\varphi/\pi$")
ax.set_ylabel("overlap per block")
ax.set_ylim(0.5, 1.02)
ax.legend(loc="lower center")
fig.tight_layout()
fig.savefig(f"{OUT}/polarization_block_overlap.pdf")

# ------------------------------------------------------------ framework figure
TEAL, TEALD, GREY, SAND, BROWN = "#e4f2f1", "#14605c", "#eeeff3", "#fbf1e1", "#7a4a14"
fig = plt.figure(figsize=(7.2, 3.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 50)
ax.axis("off")


def box(x, y, w, h, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec="none"))


def txt(x, y, s, size=8.5, color=INK, weight="normal", ha="left"):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va="center")


box(1, 33, 30, 15.5, TEAL)
txt(3, 46, "Round null cone", 9.3, weight="bold")
txt(3, 43.3, "Fixed corner area, inner cut", 8, INK2)
ax.plot([6, 22], [37.2, 35.8], color=TEALD, lw=1.1)
ax.plot([6, 22], [38.8, 41.2], color=TEALD, lw=1.1)
ax.add_patch(Ellipse((6, 38), 1.0, 1.6, fc="none", ec=TEALD, lw=1.1))
ax.add_patch(Ellipse((22, 38.5), 2.2, 5.4, fc="none", ec=TEALD, lw=1.1))
txt(4.2, 35.0, r"$v=\varepsilon$", 8, TEALD)
txt(24.2, 38.5, r"$v=1$", 8, TEALD)

box(35, 33, 30, 15.5, TEAL)
txt(37, 46, "Raychaudhuri focusing", 9.3, weight="bold")
txt(37, 43.3, r"Shear accumulates as $\Xi(v,y)\geq 0$", 8, INK2)
txt(50, 39.3, r"$\partial_v u = b\,e^{\Xi}$", 12, TEALD, ha="center")
txt(37, 35.3, "Clock: mean affine length", 8, INK2)

box(69, 33, 30, 15.5, TEAL)
txt(71, 46, "Regulated quantum clock", 9.3, weight="bold")
txt(71, 42.8, "Two linearized polarizations", 8, INK2)
txt(71, 39.8, r"Tensor harmonics $2\leq\ell\leq L$", 8, INK2)
txt(71, 36.8, r"Radial Fourier pairs $n\leq N_r$", 8, INK2)
txt(71, 34.4, r"Weyl ordering, then $e^{\hat\Xi/2}$", 8, INK2)
for x0 in (31.4, 65.4):
    ax.annotate("", xy=(x0 + 3.2, 40.7), xytext=(x0, 40.7),
                arrowprops=dict(arrowstyle="-|>", color=TEALD, lw=1.2))

box(1, 18, 98, 12.5, GREY)
txt(3, 28.2, "Proved at every resolution, in every regular representation", 8.5, TEALD, weight="bold")
txt(3, 24.6, r"Corner zero-point bound  $\bullet$  Integrated-clock obstruction: $t_N[\psi]\geq b\,\delta_N\,e^{B_N/2}\|\psi\|^2\to\infty$", 9)
txt(3, 20.8, r"Covariance under Weyl intertwiners  $\bullet$  Invariance under the polarization rotation $R$ (E$\leftrightarrow$B)", 9)

txt(1.5, 15.2, "Questions that remain open", 9.5, BROWN, weight="bold")
for x0, head, l1, l2 in ((1, "Q1  Subtracted clock", "Does a reference subtraction", "yield a densely defined clock?"),
                         (35, "Q2  Compatibility classes", "Are clock-compatible states", "equivalent up to a rotation $e^{\\varphi R}$?"),
                         (69, "Q3  Labelled observables", "Do parity-labelled observables", "separate clock-identical sectors?")):
    box(x0, 1, 30, 12, SAND)
    txt(x0 + 2, 10.4, head, 9, BROWN, weight="bold")
    txt(x0 + 2, 6.6, l1, 8)
    txt(x0 + 2, 3.6, l2, 8)
fig.savefig(f"{OUT}/zero_point_focusing_framework.pdf")
print("figures written")

"""Numerical checks for the zero-point obstruction of the null-cone gravitational clock.

All quantities refer to one angular channel of the round-cone model with the radial
Fourier regulator of the article, in units hbar/c_b = 1 (multiply by
hbar/c_b = 16 pi l_P^2 / b^2 to restore units). The script

  E0  checks the Darboux normalization of the radial basis and the diagonal form K'';
  E1  computes the exact ground value of the corner exponent K(1) and compares it with
      the comparison bound sum_n a_n;
  E2  computes the ground value of the restricted exponent K(v) as a function of v;
  E3  checks the matrix inequality K(v) >= K''/2 on the strip 1 - (1-eps)/(8 N_r) <= v <= 1
      and locates the widest strip on which it holds;
  E4  evaluates the logarithm of the lower bound on the clock form;
  E5  checks the polarization-rotation identity by covariance contraction with explicit
      electric- and magnetic-parity tensor harmonics;
  E6  evaluates the per-block overlap of rotated squeezed states;
  E7  compares first and exponential moments of a single-mode quadratic exponent.

Quadrature refinement: every matrix is computed with n_q and 2 n_q Gauss-Legendre nodes
and the larger of the two differences is reported.

Usage: python3 zero_point_numerics.py [output_directory]
"""
import json
import os
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


# ---------------------------------------------------------------- radial model
def gauss(a, b, n):
    x, w = leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def radial(eps, m, s):
    """Profiles h and dh/dv of e_1..e_m, f_1..f_m (c_b = 1) at the points s."""
    d = 1.0 - eps
    x = (s - eps) / d
    h, dh = [], []
    for kind in "ef":
        for n in range(1, m + 1):
            amp = 1.0 / np.sqrt(2.0 * np.pi * n)
            k = 2.0 * np.pi * n / d
            if kind == "e":
                chi, dchi = amp * (np.cos(2 * np.pi * n * x) - 1), -amp * k * np.sin(2 * np.pi * n * x)
            else:
                chi, dchi = amp * np.sin(2 * np.pi * n * x), amp * k * np.cos(2 * np.pi * n * x)
            h.append(chi / s)
            dh.append(dchi / s - chi / s**2)
    return np.array(h), np.array(dh)


def forms(eps, m, v, nq):
    """Omega, K(v) and the corner comparison form K'' on V_N for one channel."""
    s, w = gauss(eps, v, nq)
    h, dh = radial(eps, m, s)
    k_v = 0.25 * (dh * (w * s)) @ dh.T
    s1, w1 = gauss(eps, 1.0, nq)
    h1, dh1 = radial(eps, m, s1)
    om = (h1 * (w1 * s1 * s1)) @ dh1.T
    om = om - om.T
    k2 = 0.25 * (dh1 * (w1 * s1 * s1)) @ dh1.T
    return om, k_v, k2


def jmat(m):
    z, i = np.zeros((m, m)), np.eye(m)
    return np.block([[z, i], [-i, z]])


def ground(k, m):
    """Ground value (units hbar) of the Weyl-quantized form z^T k z: sum of symplectic eigenvalues."""
    ev = np.linalg.eigvals(jmat(m) @ k)
    return float(np.sort(np.abs(ev.imag))[::2].sum())


def nq_for(m):
    return max(200, 40 * m)


def refined(func, m):
    a, b = func(nq_for(m)), func(2 * nq_for(m))
    return b, abs(b - a)


results = {}

# ---------------------------------------------------------------- E0
log("E0: Darboux normalization and diagonal comparison form")
e0 = []
for eps in (0.05, 0.2, 0.5):
    for m in (5, 20):
        om, _, k2 = forms(eps, m, 1.0, 2 * nq_for(m))
        a = np.pi * np.arange(1, m + 1) / (4 * (1 - eps))
        e0.append(dict(eps=eps, Nr=m, omega_err=float(abs(om - jmat(m)).max()),
                       diag_err=float(abs(k2 - np.diag(np.r_[a, a])).max())))
        log(f"   eps={eps} Nr={m}: |Omega-J|={e0[-1]['omega_err']:.1e}  |K''-diag|={e0[-1]['diag_err']:.1e}")
results["E0"] = e0

# ---------------------------------------------------------------- E1
log("E1: exact corner ground value versus comparison bound")
e1 = {}
for eps in (0.05, 0.2, 0.5):
    rows = []
    for m in (1, 2, 4, 8, 16, 32):
        g, err = refined(lambda nq: ground(forms(eps, m, 1.0, nq)[1], m), m)
        bound = np.pi * m * (m + 1) / (8 * (1 - eps))
        rows.append(dict(Nr=m, ground=g, quad_err=err, bound=bound, ratio=g / bound))
        log(f"   eps={eps} Nr={m:2d}: ground={g:11.4f}  bound={bound:11.4f}  ratio={g / bound:.4f}  quad={err:.1e}")
    e1[str(eps)] = rows
results["E1"] = e1

# ---------------------------------------------------------------- E2
log("E2: ground value of the restricted exponent K(v)")
e2 = {}
eps = 0.2
vgrid = np.linspace(eps + 0.02, 1.0, 41)
for m in (4, 8, 16):
    gs = [ground(forms(eps, m, v, nq_for(m))[1], m) for v in vgrid]
    e2[str(m)] = dict(v=vgrid.tolist(), ground=gs)
    log(f"   Nr={m}: g(v)/g(1) at v=0.6: {np.interp(0.6, vgrid, gs) / gs[-1]:.3f}")
results["E2"] = e2

# ---------------------------------------------------------------- E3
log("E3: matrix order K(v) >= K''/2 on the strip")
e3 = []
for eps in (0.05, 0.2, 0.5):
    for m in (1, 4, 16):
        nq = nq_for(m)
        k2 = forms(eps, m, 1.0, nq)[2]
        li = np.linalg.inv(np.linalg.cholesky(k2))

        def lam_min(v):
            return float(np.linalg.eigvalsh(li @ forms(eps, m, v, nq)[1] @ li.T).min())

        delta = (1 - eps) / (8 * m)
        strip = min(lam_min(v) for v in np.linspace(1 - delta, 1.0, 9))
        # widest strip: scan downward from v = 1 until the generalized eigenvalue drops below 1/2
        vs = np.linspace(1.0, eps + 1e-3, 400)
        vstar = eps
        for v in vs:
            if lam_min(v) < 0.5:
                vstar = v
                break
        e3.append(dict(eps=eps, Nr=m, delta=delta, min_gen_eig_on_strip=strip, widest_strip=1 - vstar))
        log(f"   eps={eps} Nr={m:2d}: delta={delta:.4f} min eig on strip={strip:.4f}  widest strip={1 - vstar:.4f}")
results["E3"] = e3

# ---------------------------------------------------------------- E4
log("E4: lower bound on the clock form under isotropic resolution")
e4 = {}
eps = 0.2
for lg in (10, 20, 35):
    b = 10.0**lg  # b / l_P
    lam = np.logspace(-0.6, 0.6, 121)  # lambda / sqrt(b l_P)
    out = []
    for x in lam:
        lam_p = x * np.sqrt(b)  # lambda / l_P
        L = max(2, int(np.ceil(2 * np.pi * b / lam_p)))
        m = max(1, int(np.ceil((1 - eps) * b / lam_p)))
        bn = np.pi * (L - 1) * (L + 3) * m * (m + 1) / ((1 - eps) * b**2)
        log_ratio = np.log(1.0 / (8 * m)) + bn / 2  # log[t_lower / ((1-eps) b)]
        out.append(log_ratio / np.log(10))
    e4[str(lg)] = dict(lam_over_sqrt_bl=lam.tolist(), log10_ratio=out)
    crossing = lam[np.argmin(np.abs(np.array(out)))]
    log(f"   b/l_P=1e{lg}: bound reaches the shear-free length at lambda = {crossing:.3f} sqrt(b l_P)")
results["E4"] = e4

# ---------------------------------------------------------------- E5
log("E5: polarization rotation by covariance contraction with explicit tensor harmonics")
import sympy as sp

th, ph = sp.symbols("theta phi", real=True)


def real_ylm(l, m):
    if m == 0:
        return sp.assoc_legendre(l, 0, sp.cos(th))
    base = sp.assoc_legendre(l, abs(m), sp.cos(th))
    return base * (sp.cos(m * ph) if m > 0 else sp.sin(abs(m) * ph))


def e_harmonic(l, m):
    y = real_ylm(l, m)
    yt, yp = sp.diff(y, th), sp.diff(y, ph)
    htt = sp.diff(y, th, 2)
    hpp = (sp.diff(y, ph, 2) + sp.sin(th) * sp.cos(th) * yt) / sp.sin(th) ** 2
    htp = (sp.diff(yt, ph) - sp.cos(th) / sp.sin(th) * yp) / sp.sin(th)
    a, bb = (htt - hpp) / 2, htp
    return sp.lambdify((th, ph), a, "numpy"), sp.lambdify((th, ph), bb, "numpy")


lmax = 4
xg, wg = leggauss(60)
thg = np.arccos(xg)
phg = np.linspace(0, 2 * np.pi, 120, endpoint=False)
TH, PH = np.meshgrid(thg, phg, indexing="ij")
W = np.outer(wg, np.full(phg.size, 2 * np.pi / phg.size))
harm = []  # (l, m, parity, a(y), b(y)) normalized so that int Y.Y = 2
for l in range(2, lmax + 1):
    for m in range(-l, l + 1):
        fa, fb = e_harmonic(l, m)
        a = np.broadcast_to(fa(TH, PH), TH.shape).astype(float)
        bb = np.broadcast_to(fb(TH, PH), TH.shape).astype(float)
        nrm = np.sqrt((W * (a**2 + bb**2)).sum())
        a, bb = a / nrm, bb / nrm
        harm.append((l, m, "E", a, bb))
        harm.append((l, m, "B", bb, -a))  # B := R E,  R(a, b) = (b, -a)
G = np.array([[(W * (h1[3] * h2[3] + h1[4] * h2[4])).sum() for h2 in harm] for h1 in harm])
gram_err = float(abs(G - np.eye(len(harm))).max())
log(f"   {len(harm)} tensor harmonics (l<=4): max |Gram - I| = {gram_err:.1e}")

eps, m, n0, r = 0.2, 4, 2, 0.7
rng = np.random.default_rng(1)
pts = [(rng.integers(0, thg.size), rng.integers(0, phg.size)) for _ in range(12)]
vsamp = (0.4, 0.7, 1.0)


def zero_point(var_q, var_p):
    """z(v,y) = (1/8) int s <dh_AB dh^AB> ds for a diagonal covariance (units hbar/c_b)."""
    out = []
    for v in vsamp:
        s, w = gauss(eps, v, 300)
        _, dh = radial(eps, m, s)
        for (i, j) in pts:
            tot = 0.0
            for k, (l, mm, par, a, bb) in enumerate(harm):
                amp2 = 2.0 * (a[i, j] ** 2 + bb[i, j] ** 2)  # sum_AB Y_AB(y)^2
                rad = (dh**2 * (w * s)).sum(axis=1)  # int s (d_s profile)^2
                tot += amp2 * (var_q[k] @ rad[:m] + var_p[k] @ rad[m:])
            out.append(tot / 8.0)
    return np.array(out)


def state(sq_parity=None, sq_l=None):
    vq, vp = [], []
    for (l, mm, par, a, bb) in harm:
        q, p = np.full(m, 0.5), np.full(m, 0.5)
        if (sq_parity is None or par == sq_parity) and (sq_l is None or l == sq_l) and sq_parity != "none":
            q[n0 - 1], p[n0 - 1] = 0.5 * np.exp(2 * r), 0.5 * np.exp(-2 * r)
        vq.append(q)
        vp.append(p)
    return np.array(vq), np.array(vp)


zA = zero_point(*state("E"))
zB = zero_point(*state("B"))
z0 = zero_point(*state("none"))
zC = zero_point(*state("E", sq_l=2))
e5 = dict(n_harmonics=len(harm), gram_err=gram_err,
          max_rel_diff_A_B=float(abs(zA - zB).max() / abs(zA).max()),
          max_rel_diff_A_vacuum=float(abs(zA - z0).max() / abs(zA).max()),
          max_rel_diff_A_C=float(abs(zA - zC).max() / abs(zA).max()))
log(f"   rel. diff A vs R(A): {e5['max_rel_diff_A_B']:.1e};  A vs vacuum: {e5['max_rel_diff_A_vacuum']:.3f};"
    f"  A vs l=2-only squeeze: {e5['max_rel_diff_A_C']:.3f}")
results["E5"] = e5

# ---------------------------------------------------------------- E6
log("E6: overlap per (E,B) block between a squeezed state and its rotation")


def block_fidelity(r, phi):
    o = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    vq, vp = np.diag([np.exp(2 * r), 1.0]), np.diag([np.exp(-2 * r), 1.0])
    v1 = np.block([[vq, np.zeros((2, 2))], [np.zeros((2, 2)), vp]])
    rot = np.block([[o, np.zeros((2, 2))], [np.zeros((2, 2)), o]])
    v2 = rot @ v1 @ rot.T
    return 1.0 / np.sqrt(np.linalg.det((v1 + v2) / 2))


phis = np.linspace(0, np.pi, 61)
e6 = {}
for r in (0.3, 0.7):
    num = np.array([block_fidelity(r, p) for p in phis])
    ana = 1.0 / (1.0 + np.sinh(r) ** 2 * np.sin(phis) ** 2)
    e6[str(r)] = dict(phi=phis.tolist(), fidelity=num.tolist(), max_err=float(abs(num - ana).max()))
    log(f"   r={r}: max |numeric - 1/(1+sinh^2 r sin^2 phi)| = {e6[str(r)]['max_err']:.1e}")
# independent check of the overlap formula by direct integration of the position wavefunctions
r, phi = 0.7, 0.9
o = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
q1 = np.diag([np.exp(2 * r), 1.0])
q2 = o @ q1 @ o.T
x = np.linspace(-9, 9, 601)
X1, X2 = np.meshgrid(x, x, indexing="ij")
XY = np.stack([X1, X2], -1)


def wave(q):
    a = np.linalg.inv(q)
    psi = np.exp(-0.5 * np.einsum("...i,ij,...j", XY, a, XY))
    return psi / np.sqrt((psi**2).sum() * (x[1] - x[0]) ** 2)


ov = (wave(q1) * wave(q2)).sum() * (x[1] - x[0]) ** 2
e6["direct_check"] = dict(r=r, phi=phi, integrated=float(ov**2),
                          formula=float(1 / (1 + np.sinh(r) ** 2 * np.sin(phi) ** 2)))
log(f"   direct wavefunction overlap: {ov**2:.6f}  formula: {e6['direct_check']['formula']:.6f}")
results["E6"] = e6

# ---------------------------------------------------------------- E7
log("E7: first versus exponential moment of a single-mode quadratic exponent")
from math import lgamma

e7 = []
for ha in (0.05, 0.2, 0.5):  # hbar * a
    rstar = float(np.arctanh(np.exp(-2 * ha)))
    for r in (0.5 * rstar, 0.9 * rstar):
        t = np.tanh(r)
        n = np.arange(0, 4000)
        logp = (np.array([lgamma(2 * k + 1) for k in n]) - 2 * np.array([lgamma(k + 1) for k in n])
                - n * np.log(4) + 2 * n * np.log(t) - np.log(np.cosh(r)))
        series = float(np.exp(logp + ha * (4 * n + 1)).sum())
        closed = float(np.exp(ha) / (np.cosh(r) * np.sqrt(1 - t**2 * np.exp(4 * ha))))
        e7.append(dict(hbar_a=ha, r_star=rstar, r=r, first_moment=float(ha * np.cosh(2 * r)),
                       exp_moment_series=series, exp_moment_closed=closed))
        log(f"   hbar a={ha}: r*={rstar:.3f}, r={r:.3f}: <H>={ha * np.cosh(2 * r):.3f}"
            f"  <e^H> series={series:.5f} closed={closed:.5f}")
results["E7"] = e7

with open(os.path.join(OUT, "zero_point_results.json"), "w") as f:
    json.dump(results, f, indent=1)
log(f"results written to {os.path.join(OUT, 'zero_point_results.json')}")

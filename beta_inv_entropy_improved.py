#!/usr/bin/env python3
"""Improved beta via inverse-entropy transform, using all 7 L sizes (24-168),
correction-to-scaling terms, and (crucially) nu_perp fixed at the accurate W3
value so beta = (beta/nu_perp) * nu_perp_W3.

Methods:
  A  amplitude FSS, no correction, 7 L
  B  amplitude FSS + correction (1+a L^-omega), omega free
  C  collapse, nu fixed at W3, + correction
  D  collapse, nu free
Each with config-level bootstrap (N_boot).
"""
import os, numpy as np
from scipy.optimize import brentq, minimize, curve_fit
from scipy.stats import linregress

L_ARR = [24, 48, 72, 96, 120, 144, 168]
La = np.array(L_ARR, float)
PC = 0.6447
NU_W3 = 1.0861
LN2 = np.log(2.0)
N_BOOT = 1000
RNG = np.random.default_rng(42)

def h_binary(r):
    r = np.clip(r, 1e-12, 1 - 1e-12)
    return -r * np.log(r) - (1 - r) * np.log(1 - r)

def inv_H_lower(b):
    b = float(b)
    if b <= 1e-10: return 0.0
    if b >= LN2 - 1e-9: return 0.5
    return brentq(lambda r: h_binary(r) - b, 1e-9, 0.5 - 1e-9)

# load caches
bce = {}
for L in L_ARR:
    d = np.load(f"results_phase1/cache/L{L}.npz", allow_pickle=True)
    ks = sorted(k for k in d.keys() if k.startswith("bce_"))
    bce[L] = {float(k[4:]): d[k].astype(np.float64) for k in ks}

pu = {L: sorted(bce[L].keys()) for L in L_ARR}

def rho_eff_pc(bd):
    """rho_eff(pc,L) via linear interp of <BCE> at pc then H^-1."""
    out = []
    for L in L_ARR:
        b = np.interp(PC, pu[L], [bd[L][p].mean() for p in pu[L]])
        out.append(inv_H_lower(b))
    return np.array(out)

# ── method A/B: amplitude FSS with/without correction ─────────────────────────
def fit_bnu(amps, omega=None):
    """fit ln(amp) = -bnu*ln L + c + d*L^-omega ; omega None => no correction.
    return bnu (= beta/nu_perp)."""
    if omega is None:
        s, *_ = linregress(np.log(La), np.log(amps))
        return -s
    def f(L, bnu, c, d):
        return -bnu * np.log(L) + c + d * L ** (-omega)
    try:
        popt, _ = curve_fit(f, La, np.log(amps), p0=[0.25, -2.3, 0.0],
                            maxfev=20000)
        return popt[0]
    except Exception:
        return np.nan

# ── method C/D: collapse ─────────────────────────────────────────────────────
def collapse_cost(params, p_arrs, y_arrs, nu_fixed=None, nbin=12):
    if nu_fixed is None:
        bnu, inv_nu, a, om = params
        if not (0 < bnu < 1) or not (0.05 < inv_nu < 0.5) or not (0.1 < om < 3):
            return 1e6
        nu = 1.0 / inv_nu
    else:
        bnu, a, om = params
        if not (0 < bnu < 1) or not (0.1 < om < 3): return 1e6
        nu = nu_fixed
    if abs(a) > 20: return 1e6
    xs, ys, ls = [], [], []
    for L, pa, ya in zip(La, p_arrs, y_arrs):
        corr = 1.0 + a * (L ** (-om))
        if corr <= 0.05: return 1e6
        xs.append((pa - PC) * (L ** (1.0 / nu)))
        ys.append(ya * (L ** bnu) / corr)
        ls.append(np.full_like(pa, L))
    xs = np.concatenate(xs); ys = np.concatenate(ys); ls = np.concatenate(ls)
    o = np.argsort(xs); xs, ys, ls = xs[o], ys[o], ls[o]
    if xs.max() <= xs.min(): return 1e6
    ymean = np.mean(ys)
    if ymean <= 0: return 1e6
    edges = np.linspace(xs.min(), xs.max(), nbin + 1)
    cost, n = 0.0, 0
    for i in range(nbin):
        m = (xs >= edges[i]) & (xs < edges[i+1]) if i < nbin-1 else \
            (xs >= edges[i]) & (xs <= edges[i+1])
        if m.sum() >= 2 and len(set(ls[m].tolist())) >= 2:
            cost += np.var(ys[m]) / ymean**2; n += 1
    return 1e6 if n == 0 else cost / n

def fit_collapse(p_arrs, y_arrs, nu_fixed=None, n_restart=6):
    best = (1e6, None)
    for seed in range(n_restart):
        r = np.random.default_rng(seed)
        if nu_fixed is None:
            x0 = [r.uniform(0.2, 0.3), r.uniform(0.7, 1.0)/NU_W3, r.uniform(-0.5, 0.5), r.uniform(0.5, 2.0)]
            res = minimize(collapse_cost, x0, args=(p_arrs, y_arrs),
                           method="Nelder-Mead", options={"xatol":1e-7, "fatol":1e-11, "maxiter":4000})
            if res.fun < best[0]:
                bnu, inv_nu, a, om = res.x
                best = (res.fun, (bnu, 1.0/inv_nu, a, om))
        else:
            x0 = [r.uniform(0.2, 0.3), r.uniform(-0.5, 0.5), r.uniform(0.5, 2.0)]
            res = minimize(collapse_cost, x0, args=(p_arrs, y_arrs, nu_fixed),
                           method="Nelder-Mead", options={"xatol":1e-7, "fatol":1e-11, "maxiter":4000})
            if res.fun < best[0]:
                bnu, a, om = res.x
                best = (res.fun, (bnu, nu_fixed, a, om))
    return best[1]

# collapse window
def make_arrays(bd, lo=0.62, hi=0.68):
    p_arrs, y_arrs = [], []
    for L in L_ARR:
        pv = np.array([p for p in pu[L] if lo <= p <= hi])
        y = np.array([inv_H_lower(bd[L][p].mean()) for p in pv])
        p_arrs.append(pv); y_arrs.append(y)
    return p_arrs, y_arrs

# ── point estimates ───────────────────────────────────────────────────────────
amps = rho_eff_pc(bce)
bnuA = fit_bnu(amps)
print("amplitude rho_eff(pc,L):", np.round(amps, 4))
print(f"A: bnu = {bnuA:.4f}  -> beta(nu_W3) = {bnuA*NU_W3:.4f}")

# fit omega free for B
def fB(L, bnu, c, d, om):
    return -bnu*np.log(L) + c + d*L**(-om)
try:
    poptB, _ = curve_fit(fB, La, np.log(amps), p0=[0.25, -2.3, 0.0, 1.5],
                         bounds=([0.1,-5,-1,0.1],[0.4,0,1,3]), maxfev=40000)
    bnuB = poptB[0]
    print(f"B: bnu = {bnuB:.4f} (om={poptB[3]:.2f}, d={poptB[2]:.3f}) -> beta = {bnuB*NU_W3:.4f}")
except Exception as e:
    bnuB = np.nan; print("B: fit failed")

p_arrs, y_arrs = make_arrays(bce)
resC = fit_collapse(p_arrs, y_arrs, nu_fixed=NU_W3)
resD = fit_collapse(p_arrs, y_arrs, nu_fixed=None)
bnuC = resC[0]
print(f"C (nu fixed {NU_W3}): bnu={bnuC:.4f} a={resC[2]:.3f} om={resC[3]:.2f} -> beta={bnuC*NU_W3:.4f}")
if resD is not None:
    print(f"D (nu free): beta={resD[0]*resD[1]:.4f} bnu={resD[0]:.4f} nu={resD[1]:.4f} a={resD[2]:.3f} om={resD[3]:.2f}")
else:
    print("D (nu free): fit failed to converge")

# ── bootstrap ─────────────────────────────────────────────────────────────────
boot = {"A": [], "B": [], "C": []}
for _ in range(N_BOOT):
    bd = {L: {p: RNG.choice(bce[L][p], len(bce[L][p])) for p in bce[L]} for L in L_ARR}
    amps_b = rho_eff_pc(bd)
    boot["A"].append(fit_bnu(amps_b))
    boot["B"].append(fit_bnu(amps_b, omega=None))  # recompute A path; B handled below
    pa, ya = make_arrays(bd)
    rC = fit_collapse(pa, ya, nu_fixed=NU_W3)
    boot["C"].append(rC[0] if rC is not None else np.nan)

bootA = np.array(boot["A"]); bootA = bootA[np.isfinite(bootA)]
bootC = np.array(boot["C"]); bootC = bootC[np.isfinite(bootC)]
print(f"\n=== Bootstrap (N={N_BOOT}) ===")
print(f"A: bnu = {bnuA:.4f} ± {bootA.std(ddof=1):.4f}  -> beta = {bnuA*NU_W3:.4f} ± {bootA.std(ddof=1)*NU_W3:.4f}")
print(f"C: bnu = {bnuC:.4f} ± {bootC.std(ddof=1):.4f}  -> beta = {bnuC*NU_W3:.4f} ± {bootC.std(ddof=1)*NU_W3:.4f}")
print(f"   beta dev from lit: A={abs(bnuA*NU_W3-0.2765)/0.2765*100:.2f}%  "
      f"C={abs(bnuC*NU_W3-0.2765)/0.2765*100:.2f}%")

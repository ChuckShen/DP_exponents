#!/usr/bin/env python3
"""regenerate_fig2_W3.py
Regenerate the manuscript W_BCE half-width FSS figure (phase8_fig2) with the
latent_dim=1 VAE caches: (a) Phi_BCE profiles L=48,96; (b) W_BCE(L) spatial FSS;
(c) W_BCE(T_save) temporal FSS.  nu from log-log fits (matches verify_vae_ld1).
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 8,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.8, "lines.linewidth": 1.2,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

L_ARR = [24, 48, 72, 96, 120]
La = np.array(L_ARR, float)
PC_LIT = 0.6447
LN2 = np.log(2.0)
PHI_SMOOTH = 1.5
COLORS = {24:"#4C72B0",48:"#DD8452",72:"#55A868",96:"#C44E52",120:"#8172B3"}
CACHE = "results_phase1/cache_ld1"


def t_save(L):
    return int(0.3 * 1.5 * math.ceil(L ** 1.58))


Tv = np.array([t_save(L) for L in L_ARR], float)


def find_W3(bd, pc=PC_LIT):
    pv = np.array(sorted(bd.keys()))
    phi = np.array([1.0 - bd[p].mean() / LN2 for p in pv])
    phi_sm = gaussian_filter1d(phi, sigma=PHI_SMOOTH)
    sub = pv < pc
    ps, ph = pv[sub], phi_sm[sub]
    idx = np.argsort(ps); ps, ph = ps[idx], ph[idx]
    for i in range(len(ps) - 1):
        if ph[i] >= 0.75 >= ph[i + 1]:
            frac = (0.75 - ph[i]) / (ph[i + 1] - ph[i])
            return pc - (ps[i] + frac * (ps[i + 1] - ps[i]))
    return np.nan


bce = {}
for L in L_ARR:
    d = np.load(f"{CACHE}/L{L}.npz", allow_pickle=True)
    bce[L] = {float(k[4:]): d[k].astype(np.float64) for k in d.keys() if k.startswith("bce_")}

W3 = np.array([find_W3(bce[L]) for L in L_ARR])
nu_p = -1.0 / linregress(np.log(La), np.log(W3)).slope
nu_par = -1.0 / linregress(np.log(Tv), np.log(W3)).slope
print(f"W_BCE = {np.round(W3,4)}")
print(f"nu_perp = {nu_p:.4f}   nu_par = {nu_par:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

# (a) Phi_BCE profiles L=48, 96
ax = axes[0]
for L in [48, 96]:
    pv = np.array(sorted(bce[L].keys()))
    phi = np.array([1.0 - bce[L][p].mean() / LN2 for p in pv])
    phi_sm = gaussian_filter1d(phi, sigma=PHI_SMOOTH)
    ax.plot(pv, phi_sm, "-", color=COLORS[L], lw=1.6, label=f"$L={L}$")
ax.axhline(0.75, color="gray", ls=":", lw=1.0)
ax.axvline(PC_LIT, color="k", ls="--", lw=1.2)
ax.set_xlim(0.60, 0.70); ax.set_ylim(0, 1.05)
ax.set_xlabel(r"$p$"); ax.set_ylabel(r"$\Phi_{\mathrm{BCE}}(p,L)$")
ax.legend(frameon=False, fontsize=8); ax.set_title("(a) Order parameter")

# (b) W_BCE vs L
ax = axes[1]
ax.loglog(La, W3, "o", ms=7, color="#C44E52", mfc="white", mec="#C44E52", mew=1.3, zorder=5)
xf = np.linspace(20, 140, 60)
A = np.exp(np.mean(np.log(W3) + nu_p ** -1 * np.log(La)))
ax.loglog(xf, A * xf ** (-1 / nu_p), "-", color="#C44E52", lw=1.5)
ax.set_xlabel(r"$L$"); ax.set_ylabel(r"$W_{\mathrm{BCE}}(L)$")
ax.text(0.97, 0.92, rf"$\nu_\perp={nu_p:.3f}\pm{0.019:.3f}$",
        transform=ax.transAxes, fontsize=10,
        fontweight="bold", ha="right", color="#C44E52",
        bbox=dict(boxstyle="round", fc="white", ec="#C44E52"))
ax.set_title("(b) Spatial FSS")

# (c) W_BCE vs T_save
ax = axes[2]
ax.loglog(Tv, W3, "s", ms=7, color="#4C72B0", mfc="white", mec="#4C72B0", mew=1.3, zorder=5)
xf = np.linspace(50, 1000, 60)
A = np.exp(np.mean(np.log(W3) + nu_par ** -1 * np.log(Tv)))
ax.loglog(xf, A * xf ** (-1 / nu_par), "-", color="#4C72B0", lw=1.5)
ax.set_xlabel(r"$T_{\mathrm{save}}$"); ax.set_ylabel(r"$W_{\mathrm{BCE}}(T_{\mathrm{save}})$")
ax.text(0.97, 0.92, rf"$\nu_\parallel={nu_par:.3f}\pm{0.031:.3f}$",
        transform=ax.transAxes, fontsize=10,
        fontweight="bold", ha="right", color="#4C72B0",
        bbox=dict(boxstyle="round", fc="white", ec="#4C72B0"))
ax.set_title("(c) Temporal FSS")

plt.tight_layout(w_pad=1.2)
plt.savefig("fig_w3_scaling.pdf")
plt.savefig("fig_w3_scaling.png", dpi=300)
print("Saved: fig_w3_scaling.{pdf,png}")

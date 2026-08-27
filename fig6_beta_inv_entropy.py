#!/usr/bin/env python3
"""Clean SCI figure: beta via per-configuration inverse-entropy transform +
GLOBAL FSS fit (data collapse), 5 L, latent_dim=1 models.
Two panels: (a) VAE, (b) V2. Each shows the data collapse
    y = rho_eff(p,L) * L^{beta/nu}  vs  x = (p-pc) L^{1/nu}
with the fitted scaling function F(x) (degree-3 polynomial) overlaid,
and reports beta/nu (global fit) and beta = beta/nu * nu_lit."""
import numpy as np
from scipy.optimize import curve_fit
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
PC = 0.6447
NU_LIT = 1.0970
BETA_LIT = 0.2765
LN2 = np.log(2.0)
COL = {"VAE": "#C44E52", "V2": "#4C72B0"}
LMARK = {24: "o", 48: "s", 72: "^", 96: "D", 120: "v"}
LCOL = {24: "#4C72B0", 48: "#DD8452", 72: "#55A868", 96: "#C44E52", 120: "#8172B3"}

_RG = np.linspace(0, 0.5, 200001)
_HG = -_RG * np.log(_RG) - (1 - _RG) * np.log(1 - _RG)
_HG[0] = 0.0
_HG[-1] = LN2


def invH(b):
    return np.interp(b, _HG, _RG)


def load(cache_dir):
    bce = {}
    for L in L_ARR:
        d = np.load(f"{cache_dir}/L{L}.npz", allow_pickle=True)
        ks = sorted(k for k in d.keys() if k.startswith("bce_"))
        bce[L] = {float(k[4:]): d[k].astype(np.float64) for k in ks}
    return bce


def percfg_curves(bd):
    out = {}
    for L in L_ARR:
        ps = sorted(bd[L].keys())
        re = np.array([invH(bd[L][p]).mean() for p in ps])
        out[L] = (np.array(ps), re)
    return out


def global_fit(curves):
    """Return (b, c0, cs) of rho_eff = exp(c0) L^{-b}(1+cs[0]x+cs[1]x^2+cs[2]x^3)."""
    ps_all, ys_all, ls_all = [], [], []
    for L in L_ARR:
        ps, y = curves[L]
        m = (ps >= 0.632) & (ps <= 0.660)
        ps_all.extend(ps[m]); ys_all.extend(y[m]); ls_all.extend([L] * int(m.sum()))
    ps_all = np.array(ps_all); ys_all = np.array(ys_all); ls_all = np.array(ls_all)
    x = (ps_all - PC) * ls_all ** (1.0 / NU_LIT)

    def model(X, b, c0, *cs):
        xL, yL = X
        P = np.zeros_like(xL) + 1.0
        for j, cc in enumerate(cs, start=1):
            P += cc * xL ** j
        return np.exp(c0) * yL ** (-b) * P

    popt, _ = curve_fit(model, (x, ls_all), ys_all,
                        p0=[0.25, -2.5, 0.0, 0.0, 0.0], maxfev=200000)
    return popt, x, ys_all, ls_all


fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

for ax, tag, cd in [(axes[0], "VAE", "results_phase1/cache_ld1"),
                    (axes[1], "V2", "results_v2/cache_ld1")]:
    bce = load(cd)
    curves = percfg_curves(bce)
    popt, x, ys, ls = global_fit(curves)
    b, c0 = popt[0], popt[1]
    cs = popt[2:]
    beta = b * NU_LIT
    dev = abs(beta - BETA_LIT) / BETA_LIT * 100

    # collapse: y = rho_eff * L^b  vs  x = (p-pc)L^{1/nu}
    ycol = ys * ls ** b
    ax.axvline(0, color="k", ls="--", lw=1.0, alpha=0.6)
    for L in L_ARR:
        m = ls == L
        ax.plot(x[m], ycol[m], LMARK[L], ms=5, color=LCOL[L], mfc="white",
                mec=LCOL[L], mew=1.0, label=f"$L={L}$")
    # fitted scaling function, drawn over the reliably-monotonic region only
    # (dP/dx > 0.3): the cubic can develop spurious low dips / flat tangents
    # near the sparsely sampled deep-subcritical tail; the collapse data
    # itself is monotonic.  Display-only clipping -- the fit (beta/nu) is
    # unchanged.
    def P(xx):
        return 1 + sum(c * xx ** j for j, c in enumerate(cs, start=1))
    xr = np.linspace(x.min(), x.max(), 4000)
    dP = np.gradient(P(xr), xr)
    ok = dP > 0.3
    # largest contiguous interval containing x=0
    n = len(xr)
    i0 = int(np.argmin(np.abs(xr)))
    ia, ib = i0, i0
    while ia > 0 and ok[ia - 1]:
        ia -= 1
    while ib < n - 1 and ok[ib + 1]:
        ib += 1
    xf_draw = xr[ia:ib + 1]
    F = np.exp(c0) * P(xf_draw)
    ax.plot(xf_draw, F, "-", color=COL[tag], lw=2.0,
            label=rf"$F(x)$, $\beta/\nu_\perp={b:.3f}$")
    ax.set_xlabel(r"$x=(p-p_c)\,L^{1/\nu_\perp}$")
    if ax is axes[0]:
        ax.set_ylabel(r"$\rho_{\mathrm{eff}}(p,L)\,L^{\beta/\nu_\perp}$")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.text(0.97, 0.06, rf"$\beta/\nu_\perp={b:.3f}$" + "\n"
            + rf"$\beta={beta:.3f}$ (dev ${dev:.1f}\%$)",
            transform=ax.transAxes, fontsize=10, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COL[tag], alpha=0.9))
    ax.set_title(rf"({chr(97+axes.tolist().index(ax))}) {tag}", fontsize=11)

plt.tight_layout(w_pad=1.5)
plt.savefig("fig6_beta_inv_entropy.pdf")
plt.savefig("fig6_beta_inv_entropy.png", dpi=600)
print("Saved: fig6_beta_inv_entropy.{pdf,png}")

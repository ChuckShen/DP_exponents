#!/usr/bin/env python3
"""Clean SCI-quality figure: VAE latent susceptibility chi_mu(p,L) + pc FSS.
Uses cached mu values with bootstrap error bars and professional styling."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

LIT = {"pc": 0.6447, "nu_perp": 1.097}
L_list = [24, 48, 72, 96, 120]
NU_P = LIT["nu_perp"]
PC = LIT["pc"]

# Color scheme (colorblind-friendly, distinct)
COLORS = {24: "#4C72B0", 48: "#DD8452", 72: "#55A868", 96: "#C44E52", 120: "#8172B3"}
MARKS = {24: "o", 48: "s", 72: "^", 96: "D", 120: "v"}

def select_ord_dim(d):
    pu = np.array(d["pu"])
    keys1 = [f"mu1_{p:.4f}" for p in pu]
    keys2 = [f"mu2_{p:.4f}" for p in pu]
    all_mu1 = np.concatenate([d[k] for k in keys1])
    all_mu2 = np.concatenate([d[k] for k in keys2])
    all_rho = np.concatenate([d[f"rho_{p:.4f}"] for p in pu])
    r1 = abs(np.corrcoef(all_mu1, all_rho)[0,1])
    r2 = abs(np.corrcoef(all_mu2, all_rho)[0,1])
    return ("mu1" if r1 >= r2 else "mu2"), max(r1, r2)

def chi_curve_with_err(d, dim, p_sub, n_boot=200):
    """Compute chi_mu(p) with bootstrap error bars."""
    pu = np.array(d["pu"])
    chi = []; err = []
    rng = np.random.default_rng(42)
    for p in p_sub:
        k = f"{dim}_{p:.4f}"
        vals = d[k]
        v0 = np.var(vals, ddof=1)
        boots = [np.var(rng.choice(vals, len(vals), replace=True), ddof=1) for _ in range(n_boot)]
        chi.append(v0); err.append(np.std(boots, ddof=1))
    return np.array(chi), np.array(err)

def parabolic_peak(x, y):
    i = int(np.argmax(y))
    if 0 < i < len(x) - 1:
        x0,x1,x2 = x[i-1],x[i],x[i+1]
        y0,y1,y2 = y[i-1],y[i],y[i+1]
        denom = (x0-x1)*(x0-x2)*(x1-x2)
        if abs(denom)>1e-14:
            A = (x2*(y1-y0)+x1*(y0-y2)+x0*(y2-y1))/denom
            B = (x2**2*(y0-y1)+x1**2*(y2-y0)+x0**2*(y1-y2))/denom
            if A < 0:
                p_star = -B/(2*A)
                if x0 <= p_star <= x2: return p_star
    return x[i]

# ── Load data & compute ──
p_sub = np.arange(0.630, 0.661, 0.002)
results = {}
for L in L_list:
    d = np.load(f"results_phase4/cache/L{L}_mu.npz", allow_pickle=True)
    dim, r = select_ord_dim(d)
    chi, chi_err = chi_curve_with_err(d, dim, p_sub)
    # smooth curve for peak finding
    chi_sm = gaussian_filter1d(chi, sigma=1.5)
    p_star = parabolic_peak(p_sub, chi_sm)
    results[L] = {"p_sub": p_sub, "chi": chi, "chi_err": chi_err,
                  "p_star": p_star, "chi_sm": chi_sm}
    print(f"L={L}: dim={dim}, r={r:.4f}, p*={p_star:.4f}")

# ── Figure ──
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))

# Panel (a): chi_mu curves with error bars
ax = axes[0]
for L in L_list:
    r = results[L]
    # plot smoothed line + error band
    ax.errorbar(r["p_sub"], r["chi"], yerr=r["chi_err"], 
                fmt=MARKS[L], ms=4, lw=0, color=COLORS[L],
                ecolor=COLORS[L], elinewidth=0.8, capsize=2, alpha=0.7,
                label=f"$L={L}$")
    ax.plot(r["p_sub"], r["chi_sm"], "-", color=COLORS[L], lw=1.5)
ax.axvline(PC, color="k", ls="--", lw=1.3)
ax.text(PC+0.0012, 0.05, r"$p_c^{\rm lit}=0.6447$", rotation=90, fontsize=7,
        va="bottom", ha="left", color="k")
ax.set_xlabel(r"$p$")
ax.set_ylabel(r"$\chi_\mu(p,L)={\rm Var}[\mu_{\rm ord}]$")
ax.set_xlim(0.628, 0.663)
ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper left")
ax.set_title("(a) latent susceptibility")

# Panel (b): p* FSS
ax = axes[1]
for L in L_list:
    p_star = results[L]["p_star"]
    x = L ** (-1.0 / NU_P)
    ax.plot(x, p_star, MARKS[L], ms=6, color=COLORS[L], mfc="white", mec=COLORS[L], mew=1.2,
            label=f"$L={L}$")
# FSS fit: p*(L) = pc + a*L^{-1/nu}
L_arr = np.array(L_list, float)
p_stars = np.array([results[L]["p_star"] for L in L_list])
x_arr = L_arr ** (-1.0 / NU_P)
c_full = np.polyfit(x_arr, p_stars, 1)
pc_full, a_full = c_full[1], c_full[0]
xx = np.linspace(0, x_arr.max()*1.1, 50)
ax.plot(xx, pc_full + a_full*xx, "--", color="steelblue", lw=1.5,
        label=rf"fit: $p_c={pc_full:.4f}$")
ax.axhline(PC, color="k", ls="--", lw=1.3)
ax.axhline(0, color="none")
ax.set_xlabel(r"$L^{-1/\nu_\perp^{\rm lit}}$")
ax.set_ylabel(r"$p^*(L)$")
ax.set_title("(b) pseudo-critical FSS")
ax.set_ylim(0.643, 0.651)
ax.legend(frameon=False, fontsize=7, loc="lower right")
# annotate pc (text placed inside axes via axes-fraction coordinates)
ax.annotate(rf"$p_c^{{\rm VAE}}={pc_full:.4f}$",
            xy=(0.03, pc_full), xycoords="data",
            xytext=(0.55, 0.82), textcoords="axes fraction",
            fontsize=8, ha="center", va="center",
            arrowprops=dict(arrowstyle="->", lw=0.8, color="gray"),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", lw=0.6, alpha=0.9))

plt.tight_layout(w_pad=1.5)
plt.savefig("fig_pc_susceptibility_clean.pdf")
plt.savefig("fig_pc_susceptibility_clean.png", dpi=600)
plt.close()
print("\nSaved: fig_pc_susceptibility_clean.{pdf,png}")
print(f"pc_full = {pc_full:.4f}  (lit={PC}, dev={abs(pc_full-PC)/PC*100:.2f}%)")

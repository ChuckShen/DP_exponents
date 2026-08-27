#!/usr/bin/env python3
"""beta_global_fss.py
High-precision beta via a GLOBAL FSS fit of the order-parameter proxy:

    rho_est(p,L) = L^{-b} * F( (p - p_c) * L^{1/nu} ),   b = beta/nu_perp

using ALL (p,L) points in the critical window (not just the pc amplitude).
F is a low-order polynomial; p_c and nu are fixed (literature), so b is the
single exponent of interest.  This uses the full p-dependence, which makes
the estimate stable against the pc-extrapolation problem that plagued the
amplitude method.

Order-parameter proxy (VAE-internal, per-config inversion, no Jensen bias):
    rho_est(p,L) = < H^{-1}(BCE_i) >_i
The per-config inverse entropy is evaluated via a lookup table.

Methods:
  'percfg'   : <H^-1(BCE)>              (pure VAE internal)
  'percfg_reg': <H^-1((BCE+0.0017)/0.9974)>  (global regression-corrected)
  'true'     : true particle density    (reference / cross-check only)

Reported: b = beta/nu  and  beta = b * nu  for nu = 1.0970 (lit) and
1.0861 (VAE W3).  Bootstrap N_boot over configs.
"""
import numpy as np
import glob
from scipy.optimize import curve_fit

L_ARR = [24, 48, 72, 96, 120]
La = np.array(L_ARR, float)
PC = 0.6447
NU_LIT = 1.0970
NU_W3 = 1.0861
BETA_LIT = 0.2765
P_LO, P_HI = 0.632, 0.660
DEG = 3
N_BOOT = 2000
SEED = 42

# inverse binary entropy lookup table
_RG = np.linspace(0, 0.5, 200001)
_HG = -_RG * np.log(_RG) - (1 - _RG) * np.log(1 - _RG)
_HG[0] = 0.0
_HG[-1] = np.log(2.0)


def invH(b):
    return np.interp(b, _HG, _RG)


def load_bce(cache_dir):
    bce = {}
    for L in L_ARR:
        d = np.load(f"{cache_dir}/L{L}.npz", allow_pickle=True)
        ks = sorted(k for k in d.keys() if k.startswith("bce_"))
        bce[L] = {float(k[4:]): d[k].astype(np.float64) for k in ks}
    return bce


def load_true_rho():
    rho = {}
    for L in L_ARR:
        ps, vals = [], []
        for f in sorted(glob.glob(f"DP_data/{L}/*.npy")):
            p = float(f.split("/")[-1][:-4])
            ps.append(p)
            vals.append(np.load(f, mmap_mode="r").mean())
        rho[L] = (np.array(ps), np.array(vals))
    return rho


def build_curves(bce, style):
    """Return {L: (p_array, rho_est_array)}."""
    out = {}
    for L in L_ARR:
        ps = sorted(bce[L].keys())
        vals = []
        for p in ps:
            arr = bce[L][p]
            if style == "percfg":
                vals.append(invH(arr).mean())
            elif style == "percfg_reg":
                vals.append(invH((arr + 0.0017) / 0.9974).mean())
            else:
                raise ValueError(style)
        out[L] = (np.array(ps), np.array(vals))
    return out


def global_fit_b(curves, nu=NU_LIT, deg=DEG, lo=P_LO, hi=P_HI):
    ps_all, ys_all, ls_all = [], [], []
    for L in L_ARR:
        ps, y = curves[L]
        m = (ps >= lo) & (ps <= hi)
        ps_all.extend(ps[m]); ys_all.extend(y[m]); ls_all.extend([L] * int(m.sum()))
    ps_all = np.array(ps_all); ys_all = np.array(ys_all); ls_all = np.array(ls_all)
    x = (ps_all - PC) * ls_all ** (1.0 / nu)

    def model(X, b, c0, *cs):
        xL, yL = X
        P = np.zeros_like(xL) + 1.0
        for j, cc in enumerate(cs, start=1):
            P += cc * xL ** j
        return np.exp(c0) * yL ** (-b) * P

    try:
        popt, _ = curve_fit(model, (x, ls_all), ys_all,
                            p0=[0.25, -2.5] + [0.0] * deg,
                            maxfev=200000)
        resid = ys_all - model((x, ls_all), *popt)
        return float(popt[0]), float(np.sqrt(np.mean(resid ** 2)))
    except Exception:
        return np.nan, np.nan


def main():
    rng = np.random.default_rng(SEED)
    import sys
    cache_dir = sys.argv[1] if len(sys.argv) > 1 else "results_phase1/cache"
    for tag, cd in [("VAE", cache_dir)]:
        bce = load_bce(cd)
        rho_true = load_true_rho()
        print("=" * 78)
        print(f"  {tag}   global FSS fit  (deg={DEG}, pc={PC}, window [{P_LO},{P_HI}])")
        print("=" * 78)

        for style in ["percfg", "percfg_reg", "true"]:
            curves = build_curves(bce, style) if style != "true" else rho_true
            b0, rms = global_fit_b(curves)
            # bootstrap
            boots = []
            for _ in range(N_BOOT):
                bd = {L: {p: rng.choice(bce[L][p], len(bce[L][p])) for p in bce[L]}
                      for L in L_ARR}
                c = build_curves(bd, style) if style != "true" else rho_true
                b_, _ = global_fit_b(c)
                if np.isfinite(b_):
                    boots.append(b_)
            boots = np.array(boots)
            bm = boots.mean(); bs = boots.std(ddof=1)
            b1 = bm * NU_LIT; s1 = bs * NU_LIT
            b2 = bm * NU_W3; s2 = bs * NU_W3
            print(f"\n  [{style:10s}]  beta/nu = {b0:.4f}  (boot {bm:.4f} ± {bs:.4f})"
                  f"  rms={rms:.2e}")
            print(f"      beta(nu=1.097) = {b1:.4f} ± {s1:.4f}   (dev "
                  f"{abs(b1-BETA_LIT)/BETA_LIT*100:.2f}%)")
            print(f"      beta(nu=1.086) = {b2:.4f} ± {s2:.4f}   (dev "
                  f"{abs(b2-BETA_LIT)/BETA_LIT*100:.2f}%)")
        print(f"\n  lit: beta/nu = {BETA_LIT/NU_LIT:.4f}, beta = {BETA_LIT}")


if __name__ == "__main__":
    main()

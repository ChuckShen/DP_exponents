#!/usr/bin/env python3
"""extract_v2_exponents.py
Extract ALL exponents from the V2 encoder model via the same pipeline as VAE:
  pc    from chi_BCE peak FSS (config bootstrap)
  nu_p, nu_par, z  from W3 (fig5/phase8 style, T_save from fig5)
  beta  from inverse-entropy amplitude FSS x nu_lit (phase7 style)
Also verifies BCE ~ H(rho). Uses results_v2/cache."""
import numpy as np
from scipy.optimize import brentq
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress

L_ARR = [24, 48, 72, 96, 120]
La = np.array(L_ARR, float)
PC = 0.6447
NU_LIT = 1.097
BETA_LIT = 0.2765
LN2 = np.log(2.0)
P_WINDOW = [0.6400, 0.6420, 0.6440, 0.6460, 0.6480, 0.6500]
N_BOOT = 1000
RNG = np.random.default_rng(1)

import math
def t_save(L): return int(0.3 * 1.5 * math.ceil(L ** 1.58))
T_SAVE = np.array([t_save(L) for L in L_ARR], float)

def h(r):
    r = np.clip(r, 1e-12, 1-1e-12)
    return -r*np.log(r) - (1-r)*np.log(1-r)
def invH(b):
    b = float(b)
    if b <= 1e-10: return 0.0
    if b >= LN2 - 1e-9: return 0.5
    return brentq(lambda r: h(r)-b, 1e-9, 0.5-1e-9)

bce = {}
for L in L_ARR:
    d = np.load(f"results_v2/cache/L{L}.npz", allow_pickle=True)
    ks = sorted(k for k in d.keys() if k.startswith("bce_"))
    bce[L] = {float(k[4:]): d[k].astype(np.float64) for k in ks}

# ── 0. BCE ~ H(rho) verification ──────────────────────────────────────────────
allb, allh = [], []
for L in L_ARR:
    for p in bce[L]:
        b = bce[L][p]
        r = np.load(f"DP_data/{L}/{p:.4f}.npy").astype(np.float64).reshape(b.shape[0], -1).mean(1)
        allb.append(b); allh.append(h(r))
allb = np.concatenate(allb); allh = np.concatenate(allh)
s, c, r2, *_ = linregress(allh, allb)
print(f"[V2] BCE~H(rho): slope={s:.4f} intercept={c:.4f} R2={r2:.4f}")

# ── 1. pc from chi_BCE ────────────────────────────────────────────────────────
def parabolic_peak(x, y):
    i = int(np.argmax(y))
    if 0 < i < len(x)-1:
        x0,x1,x2=x[i-1],x[i],x[i+1]; y0,y1,y2=y[i-1],y[i],y[i+1]
        den=(x0-x1)*(x0-x2)*(x1-x2)
        if abs(den)>1e-14:
            A=(x2*(y1-y0)+x1*(y0-y2)+x0*(y2-y1))/den
            B=(x2**2*(y0-y1)+x1**2*(y2-y0)+x0**2*(y1-y2))/den
            if A<0 and x0<=-B/(2*A)<=x2: return -B/(2*A)
    return x[i]

def pc_from_chi(bd):
    pstars=[]
    for L in L_ARR:
        pv=sorted(bd[L].keys())
        chi=np.array([L*np.var(bd[L][p]) for p in pv])
        pstars.append(parabolic_peak(np.array(pv), gaussian_filter1d(chi,2.0)))
    x=La**(-1.0/NU_LIT)
    return float(np.polyfit(x,np.array(pstars),1)[1])

# ── 2. W3 -> nu_p, nu_par ─────────────────────────────────────────────────────
def find_W3(bd, pc=PC):
    pv=np.array(sorted(bd.keys()))
    phi=np.array([1.0-bd[p].mean()/LN2 for p in pv])
    phi_sm=gaussian_filter1d(phi,1.5)
    sub=pv<pc; ps,ph=pv[sub],phi_sm[sub]
    idx=np.argsort(ps); ps,ph=ps[idx],ph[idx]
    for i in range(len(ps)-1):
        if ph[i]>=0.75>=ph[i+1]:
            f=(0.75-ph[i])/(ph[i+1]-ph[i])
            return pc-(ps[i]+f*(ps[i+1]-ps[i]))
    return np.nan

def nu_ll(x,y):
    m=np.isfinite(y)&(y>0)
    s,*_=linregress(np.log(x[m]),np.log(y[m]))
    return -1.0/s

# ── 3. beta via inverse entropy ───────────────────────────────────────────────
def amps_from(bd):
    amps=[]
    for L in L_ARR:
        xs=np.array([p-PC for p in P_WINDOW])
        lnr=np.array([np.log(invH(bd[L][min(bd[L].keys(),key=lambda k:abs(k-p))].mean()))
                      for p in P_WINDOW])
        amps.append(np.exp(np.polyfit(xs,lnr,1)[1]))
    return np.array(amps)

def bnu_from(amps):
    s,*_=linregress(np.log(La),np.log(amps))
    return -s

# ── point estimates ───────────────────────────────────────────────────────────
pc_v2 = pc_from_chi(bce)
W3 = np.array([find_W3(bce[L]) for L in L_ARR])
nu_p_v2 = nu_ll(La, W3); nu_par_v2 = nu_ll(T_SAVE, W3)
amps = amps_from(bce); bnu_v2 = bnu_from(amps)
beta_v2 = bnu_v2 * NU_LIT
print(f"[V2] pc={pc_v2:.4f}  nu_p={nu_p_v2:.4f}  nu_par={nu_par_v2:.4f}  "
      f"z={nu_par_v2/nu_p_v2:.4f}  bnu={bnu_v2:.4f}  beta={beta_v2:.4f}")

# ── bootstrap ─────────────────────────────────────────────────────────────────
boots = {"pc": [], "nup": [], "nupar": [], "bnu": []}
for _ in range(N_BOOT):
    bd = {L: {p: RNG.choice(bce[L][p], len(bce[L][p])) for p in bce[L]} for L in L_ARR}
    boots["pc"].append(pc_from_chi(bd))
    w = np.array([find_W3(bd[L]) for L in L_ARR])
    boots["nup"].append(nu_ll(La, w)); boots["nupar"].append(nu_ll(T_SAVE, w))
    boots["bnu"].append(bnu_from(amps_from(bd)))

for k in boots:
    a = np.array(boots[k]); a = a[np.isfinite(a)]
    print(f"[V2 boot] {k:6s} ± {a.std(ddof=1):.5f}")
sbnu = np.array(boots["bnu"]); sbnu = sbnu[np.isfinite(sbnu)].std(ddof=1)
sb = sbnu * NU_LIT
print(f"[V2] beta = {beta_v2:.4f} ± {sb:.4f}  (dev {abs(beta_v2-BETA_LIT)/BETA_LIT*100:.2f}%)")

#!/usr/bin/env python3
"""
fig_bce_h.py — Journal-quality Figure 3: BCE vs H(rho) verification.
Three panels (a,b,c) with panel labels, no titles (moved to caption).
Output: PDF for LaTeX inclusion.
"""
import numpy as np, torch, torch.nn.functional as F, os, glob
from torch.utils.data import Dataset, DataLoader
from scipy.stats import pearsonr, linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Serif",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 6.5, "lines.linewidth": 1.2,
    "figure.dpi": 300, "savefig.dpi": 300,
})

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = {"data_root": "DP_data", "model_dir": "models_vae_ld1",
       "L_list": [24, 48, 72, 96, 120], "p_range": (0.55, 0.75),
       "batch_size": {24:256, 48:128, 72:64, 96:64, 120:32},
       "num_workers": 4}

class Encoder(torch.nn.Module):
    def __init__(self, ld, ch):
        super().__init__(); c=ch
        self.conv=torch.nn.Sequential(
            torch.nn.Conv2d(1,c[0],4,2,1),torch.nn.BatchNorm2d(c[0]),torch.nn.LeakyReLU(0.2),
            torch.nn.Conv2d(c[0],c[1],4,2,1),torch.nn.BatchNorm2d(c[1]),torch.nn.LeakyReLU(0.2),
            torch.nn.Conv2d(c[1],c[2],4,2,1),torch.nn.BatchNorm2d(c[2]),torch.nn.LeakyReLU(0.2))
        self.pool=torch.nn.AdaptiveAvgPool2d((4,4))
        self.fc_mu=torch.nn.Linear(c[2]*16,ld); self.fc_logvar=torch.nn.Linear(c[2]*16,ld)
    def forward(self,x): h=self.pool(self.conv(x)).flatten(1); return self.fc_mu(h),self.fc_logvar(h)
class Decoder(torch.nn.Module):
    def __init__(self,ld,ch,tL,oL):
        super().__init__(); c=ch[::-1]; self.tL=tL; self.oL=oL
        self.fc=torch.nn.Linear(ld,c[0]*16)
        self.deconv=torch.nn.Sequential(
            torch.nn.ConvTranspose2d(c[0],c[1],4,2,1),torch.nn.BatchNorm2d(c[1]),torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(c[1],c[2],4,2,1),torch.nn.BatchNorm2d(c[2]),torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(c[2],1,4,2,1),torch.nn.Sigmoid())
    def forward(self,z):
        h=self.fc(z).view(z.size(0),-1,4,4)
        return F.interpolate(self.deconv(h),size=(self.tL,self.oL),mode='bilinear',align_corners=False)
class VAE(torch.nn.Module):
    def __init__(self,ld,ch,tL,oL):
        super().__init__()
        self.encoder=Encoder(ld,ch)
        self.decoder=Decoder(ld,ch,tL,oL)
    def forward(self,x):
        B,_,Ti,Li=x.shape; mu,lv=self.encoder(x); return self.decoder(mu),mu,lv

def binary_entropy(rho):
    rho=np.clip(rho,1e-10,1-1e-10)
    return -rho*np.log(rho)-(1-rho)*np.log(1-rho)

def main():
    all_bce, all_hrho, all_rho, all_L, all_p = [], [], [], [], []
    for L in CFG["L_list"]:
        mp=f"{CFG['model_dir']}/vae_L{L}.pt"
        if not os.path.exists(mp): continue
        T_ = None
        # collect p files
        pfiles=[]
        for f in sorted(glob.glob(f"{CFG['data_root']}/{L}/*.npy")):
            p=float(os.path.splitext(os.path.basename(f))[0])
            if CFG["p_range"][0]<=p<=CFG["p_range"][1]: pfiles.append(p)
        Tmax=0
        for p in pfiles:
            d=np.load(f"{CFG['data_root']}/{L}/{p:.4f}.npy",mmap_mode='r')
            Tmax=max(Tmax,d.shape[1])
        vae=VAE(1,[32,64,128],Tmax,L).to(DEVICE)
        vae.load_state_dict(torch.load(mp,map_location=DEVICE,weights_only=True),strict=False); vae.eval()
        items=[]
        for p in pfiles:
            d=np.load(f"{CFG['data_root']}/{L}/{p:.4f}.npy").astype(np.float32)
            if d.shape[1]<Tmax:
                d=np.concatenate([d,np.zeros((d.shape[0],Tmax-d.shape[1],d.shape[2]),np.float32)],1)
            for i in range(len(d)):
                items.append((torch.from_numpy(d[i][np.newaxis].copy()),float(p),float(d[i].mean())))
        ds=type("D",(Dataset,),{"__len__":lambda s:len(items),"__getitem__":lambda s,i:items[i]})()
        ld=DataLoader(ds,batch_size=CFG["batch_size"].get(L,64),shuffle=False,num_workers=CFG["num_workers"])
        with torch.no_grad():
            for x,pv,rv in ld:
                x=x.to(DEVICE); recon,_,_=vae(x)
                bce=F.binary_cross_entropy(recon,x,reduction='none').mean(dim=(1,2,3)).cpu().numpy()
                rho=rv.numpy(); h=binary_entropy(rho)
                all_bce.extend(bce.tolist()); all_hrho.extend(h.tolist())
                all_rho.extend(rho.tolist()); all_L.extend([L]*len(bce)); all_p.extend([float(v) for v in pv])
        del vae; torch.cuda.empty_cache()

    all_bce=np.array(all_bce); all_hrho=np.array(all_hrho)
    all_rho=np.array(all_rho); all_L=np.array(all_L); all_p=np.array(all_p)
    slope_g,intercept_g,r_g,_,_=linregress(all_hrho,all_bce)
    r2=r_g**2
    print(f"N={len(all_bce)}, R^2={r2:.6f}, slope={slope_g:.6f}, intercept={intercept_g:.6f}")

    cols=plt.cm.viridis(np.linspace(0.1,0.9,len(CFG["L_list"])))
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.2))

    # (a) scatter
    ax=axes[0]
    for i,L in enumerate(CFG["L_list"]):
        idx=np.where(all_L==L)[0]
        np.random.seed(42); idx_s=np.random.choice(idx,min(500,len(idx)),replace=False)
        ax.scatter(all_hrho[idx_s],all_bce[idx_s],s=5,alpha=0.4,color=cols[i],label=f"L={L}")
    h_range=np.linspace(all_hrho.min()*0.95,all_hrho.max()*1.05,100)
    ax.plot(h_range,h_range,'k-',lw=1.5)
    ax.plot(h_range,slope_g*h_range+intercept_g,'r--',lw=1.2)
    ax.set_xlabel(r"$H(\rho)$"); ax.set_ylabel(r"BCE")
    ax.legend(frameon=False,fontsize=6)
    ax.set_title("(a)",fontsize=10)

    # (b) residual
    ax=axes[1]; residual=all_bce-all_hrho
    bins=np.linspace(0,0.5,30); bc=0.5*(bins[:-1]+bins[1:]); br=[]; bs=[]
    for k in range(len(bins)-1):
        m=(all_rho>=bins[k])&(all_rho<bins[k+1])
        if m.sum()>10: br.append(residual[m].mean()); bs.append(residual[m].std())
        else: br.append(np.nan); bs.append(np.nan)
    br=np.array(br); bs=np.array(bs)
    ax.axhline(0,color='k',ls='--',lw=1)
    ax.fill_between(bc,br-bs,br+bs,alpha=0.3,color='steelblue')
    ax.plot(bc,br,'b-o',ms=3,lw=1.2)
    ax.set_xlabel(r"$\rho$"); ax.set_ylabel(r"BCE$-H(\rho)$")
    ax.set_title("(b)",fontsize=10)

    # (c) per-p mean
    ax=axes[2]
    for i,L in enumerate(CFG["L_list"]):
        ml=all_L==L; pu=sorted(set(np.round(all_p[ml],4).tolist()))
        bm=[]; hm=[]
        for p in pu:
            m=ml&(np.abs(all_p-p)<1e-5)
            bm.append(all_bce[m].mean()); hm.append(all_hrho[m].mean())
        ax.plot(pu,bm,'o-',ms=3,lw=1.2,color=cols[i])
        ax.plot(pu,hm,'--',lw=1.2,color=cols[i],alpha=0.6)
    ax.set_xlabel(r"$p$"); ax.set_ylabel(r"$\langle\mathrm{BCE}\rangle,\;H(\langle\rho\rangle)$")
    ax.set_xlim(0.58,0.72)
    ax.set_title("(c)",fontsize=10)

    fig.tight_layout(w_pad=1.2)
    fig.savefig("fig_bce_h.pdf",bbox_inches='tight',pad_inches=0.02)
    plt.close()
    print("Saved: fig_bce_h.pdf")

if __name__=="__main__":
    main()

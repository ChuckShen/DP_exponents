# Architecture-Independent Machine Learning Extraction of Directed Percolation Critical Exponents

This repository contains the code and data-processing scripts accompanying the paper
**《有向逾渗临界指数的架构无关机器学习提取》**
(*Architecture-Independent Machine Learning Extraction of Directed Percolation Critical Exponents*),
submitted to *Science China Physics, Mechanics & Astronomy*.

## Overview

We extract the critical exponents of (1+1)-dimensional directed percolation (DP) using three
neural networks spanning two training paradigms (generative VAE vs. discriminative SNN) and
different encoder topologies. The key methodological finding is an information-theoretic relation
between the VAE per-pixel reconstruction loss (BCE) and the binary entropy H(ρ) of DP configurations,
which enables extraction of the order-parameter exponent β via a per-configuration inverse-entropy
transform ρ_eff = ⟨H⁻¹(BCE)⟩.

## Directory layout

```
*.py            Figure-reproduction and exponent-extraction scripts (run from repo root)
data/           generate_dp_data.py — Monte Carlo generation of DP configurations
train/          VAE / V2 training scripts (latent dim = 1 and general)
snn_results/    Pre-computed SNN observables used by Figure 7 and Table 1
models_vae_ld1/ Trained VAE models (L = 24, 48, 72, 96, 120)
models_v2_ld1/  Trained V2 models (L = 24, 48, 72, 96, 120)
results_*/      Pre-computed intermediate caches (BCE / chi_mu observables per L)
```

## Requirements

- Python 3.8+
- PyTorch (with CUDA recommended for training)
- NumPy, SciPy
- Matplotlib

## Data

The raw DP configurations are **not** shipped (≈19 GB). Generate them with:

```bash
python data/generate_dp_data.py
```

This produces, for each system size L in {24, 48, 72, 96, 120}, a set of
`DP_data/{L}/{p:.4f}.npy` arrays containing space-time configurations for
p ∈ [0.55, 0.75].

## Training

```bash
# VAE (latent dim = 1, the models used in the paper)
python train/train_vae_ld1.py

# V2 (second encoder topology, latent dim = 1)
python train/train_vae_v2_ld1.py
```

Trained models are saved to `models_vae_ld1/` and `models_v2_ld1/` (the shipped `.pt`
files are the ones used to produce the paper's figures and Table 1).

## Reproducing figures

Run from the repository root (so relative data paths resolve):

```bash
python fig_dp_configs.py                # Figure 1: DP configurations (needs DP_data)
python fig2_vae_architecture.py         # Figure 2: VAE architecture (schematic)
python fig_bce_h.py                     # Figure 3: BCE ≈ H(ρ) verification (needs DP_data)
python fig_pc_susceptibility_clean.py   # Figure 4: chi_BCE susceptibility + p_c FSS
python regenerate_fig2_W3.py            # Figure 5: W_BCE width FSS (nu_perp, nu_par)
python fig6_beta_inv_entropy.py         # Figure 6: beta via global FSS (data collapse)
python fig_snn_chi_S_final.py           # Figure 7: SNN chi_S / HWHM / p_c
```

Figure scripts marked "needs DP_data" require `DP_data/` to be generated first.
The other figure scripts use the pre-computed caches in `results_*/` and `snn_results/`,
so they run without the raw data.

## Extracting exponents

```bash
# beta via per-configuration inverse-entropy + global FSS (VAE)
python beta_global_fss.py

# alternate beta estimator (two-stage, improved inverse entropy)
python beta_inv_entropy_improved.py

# V2 exponents (needs DP_data)
python extract_v2_exponents.py

# Table 1 error budget (VAE / SNN / V2 comparisons)
python compute_table1_errors.py
```

## Figures ↔ paper mapping

| Figure | Script | Content |
|--------|--------|---------|
| Fig. 1 | `fig_dp_configs.py` | DP space-time configurations (sub/supercritical) |
| Fig. 2 | `fig2_vae_architecture.py` | VAE architecture |
| Fig. 3 | `fig_bce_h.py` | BCE ≈ H(ρ) relation |
| Fig. 4 | `fig_pc_susceptibility_clean.py` | χ_BCE susceptibility and p_c FSS |
| Fig. 5 | `regenerate_fig2_W3.py` | W_BCE width FSS → ν_⊥, ν_∥ |
| Fig. 6 | `fig6_beta_inv_entropy.py` | β global FSS data collapse |
| Fig. 7 | `fig_snn_chi_S_final.py` | SNN observables and exponents |

## Citation

If you use this code, please cite the paper (to be updated with DOI upon publication).

## License

All code is released under the MIT License. See [LICENSE](LICENSE).

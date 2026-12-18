# SPEC_SCZ_M3B_DENSITY_FACTORIAL — Complete 2×2 Density × Efficacy Factorial Separating Mean Conductance, Shot Variance, and Structural PV Cell Loss

**Status:** CLOSED (`MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`, `n = 5`, `origin/dev @ 2047318`; sealed pre-execution `5e3ccf5`)  
**Programme:** `SCZ` / `LANSA-SCZ` (Follow-up to `SCZ-M1–M4` `origin/dev @ da4c5c6`; unblocked by `media-2.xlsx`)  
**Execution Authority:** `jaxfne==0.5.17` (`/home/hamm/.venvs/jomission0517gpu`, `envbind` digest `c0a211045f9587e5f55e6c69542c14a976d650482286310f01ddde72547e508f`), 5,000-neuron LANSA column, finite LSA `O1_LSA_excl0.030`, `JAX_DEFAULT_MATMUL_PRECISION=highest`.  
**Memory Safety Contract:** Subprocess-per-seed isolation (`--seed <S>` checkpoints to `~/.cache/claude-tmp/jomission_scz_m3b/seed_<S>.json` and exits; abort if `MemAvailable < 25 GiB`; per-arm cache clear).  
**Scope & Firewall:** Zero gamma-band input power; zero fitting to empirical SCZ outcomes; never touch `manifests/sealed_artifacts.json`, `paper/jomission_lansa_v4_herrera/`, `paper/jomission_lansa_v5/`, `seed 2026`, or `origin/main`.

---

## 1. Scientific Question & OCMA Analytical Derivation (`(+1,-1)` + `(+1,+1)` EMS)

`SCZ-M1–M4` (`origin/dev @ da4c5c6`) falsified the naive assumption that 50% structural PV cell loss (`M3_PV_Density_Loss`: $N/2, 2g$) is equivalent to 50% PV synaptic efficacy loss (`M1_PV_Output_Loss`: $N, g/2$), showing `C3 (M3 - M1): r_gm40 = +0.5000 [+0.3372, +0.6628]` ($d_z = +7.63$) and `comp_PV = +4.57e7 [+9.09e6, +8.24e7]`.

To complete the exact **2×2 biophysical factorial (`PV Density × Synaptic Efficacy`)**, we add the missing cell — **uncompensated 50% PV cell loss** (`M3u`: $N/2, 1g$, where mean total conductance $N g$ matches `M1` exactly while single-cell shot variance $N g^2$ is $2\times$ higher than `M1`):

| Arm | `S_PV` Density ($N$) | `S_PV -> {S_E, S_PV}` Efficacy ($g$) | Mean Conductance ($N g$) | Coherent Power Scaling ($(Ng)^2$) | Shot-Noise Self-Power ($N g^2$) |
|---|---:|---:|---:|---:|---:|
| `D1_G1_Healthy` (`M0`) | `1.0 N` | `1.0 g` | `1.00` | `1.00` | `1.00` |
| `D1_G05_EfficacyLoss` (`M1`) | `1.0 N` | `0.5 g` | `0.50` | `0.25` | `0.25` |
| `D05_G1_UncompLoss` (`M3u`) | `0.5 N` | `1.0 g` | `0.50` | `0.25` | **`0.50` (`2×` M1)** |
| `D05_G2_CompLoss` (`M3c`) | `0.5 N` | `2.0 g` | `1.00` | `1.00` | **`2.00` (`2×` M0)** |

**Falsifiable Predictions (at homeostatically matched firing rates on `StimDC` & `Spont`):**
1. **Mean-Conductance Dominance (`M3u ≈ M1` on `r_gm40` and `comp_PV`, both `<< M0` and `<< M3c`):** Because coherent cross-cell power accounts for `~94%` of superficial gamma LFP (`sup_f_cross_gamma ≈ 0.94`), halving mean conductance $N g$ — whether via cell loss (`M3u`) or synaptic efficacy loss (`M1`) — should collapse `comp_PV` (`~0.25–0.35×` of `M0`) and degrade `r_gm40` relative to `M0` and `M3c`.
2. **Shot-Variance & Spatial-Sampling Separation (`M3u` vs `M1`, and `M3c` vs `M0`):** At identical mean conductance $N g$, `0.5 N` arms (`M3u`, `M3c`) have `2×` per-synapse shot variance $N g^2$ and half the spatial cell density, predicting lower `S_epv_gamma_coh` and flatter aperiodic slope (`chi_12_140`) relative to their mean-conductance-matched `1.0 N` counterparts (`M1`, `M0`).

---

## 2. Frozen Experimental Protocol & Decision Rules

- **Seeds:** `n = 5` paired development seeds `[1001, 1002, 1003, 1004, 1005]` (`df = 4`, $t_{0.975,4} = 2.77645$).
- **Exact Parity Check:** `D1_G1_Healthy`, `D1_G05_EfficacyLoss`, and `D05_G2_CompLoss` on seeds `[1001, 1002, 1003]` must match `results/lansa_scz/scz_m1_m4_discrimination_v1.json` `M0`, `M1`, `M3` (`max_abs_err < 1e-4`).
- **Pre-Specified Paired Contrasts (`StimDC`, `n = 5, df = 4`, 95% $t$-CI, Cohen's $d_z$):**
  - `C1_MeanCond_Effect`: `0.5*((M0 + M3c) - (M1 + M3u))` — main effect of mean inhibitory conductance $N g$ (`1.0` vs `0.5`).
  - `C2_Density_At_MatchedCond`: `0.5*((M3c - M0) + (M3u - M1))` — pure structural density / shot-variance effect at matched $N g$.
  - `C3_Uncomp_vs_Healthy` (`M3u - M0`): Direct pathology impact of uncompensated 50% PV cell loss.
  - `C4_Comp_Rescue` (`M3c - M3u`): Direct causal rescue achieved by `2×` homeostatic synaptic upscaling in remaining PV cells.
  - `C5_Uncomp_vs_Efficacy` (`M3u - M1`): Direct test of uncompensated cell loss vs. synaptic efficacy loss at matched `0.5 Ng`.
- **Frozen Verdict Rule:**
  - `MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`: `C1` (`r_gm40` and `comp_PV` CIs strictly > 0) AND `C4` (`r_gm40` CI > 0) AND `C2` (`S_epv_gamma_coh` or `chi_12_140` CI excludes 0).
  - `MEAN_CONDUCTANCE_ONLY`: `C1` and `C4` (`r_gm40` CIs > 0), while `C2` spans 0 on all coherence/slope observables.
  - `DENSITY_LOSS_IRREVERSIBLE`: `C3` (`r_gm40` CI < 0) AND `C4` (`r_gm40` CI spans 0 or < 0).
  - `NULL_OR_INCONCLUSIVE`: Otherwise.

---

## 3. Outputs & Verification
- Script: `scripts/run_scz_m3b_density_factorial.py`
- Tests: `tests/test_scz_m3b_density_factorial.py`
- Receipt: `results/lansa_scz/scz_m3b_density_factorial_v1.json`
- Figure: `results/lansa_scz/fig_scz_m3b_density_factorial.png`

---

## 4. Observed `n = 5` Results (`MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`, `jaxfne==0.5.17`)

- **Receipt:** `results/lansa_scz/scz_m3b_density_factorial_v1.json` (`fig_scz_m3b_density_factorial.png`, `jaxfne==0.5.17`, `envbind` digest `c0a211045f95`, `seeds = [1001..1005]`, `m1_m4_parity_max_abs_err = 0.0`, `kirchhoff_err = 1.18e-16`, `max_seed_peak_rss_mib = 6019.5 MiB`).
- **Frozen Decision Verdict:** **`MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`** (`C1` and `C4` strictly > 0 on `r_gm40` and `comp_PV`, and `C2` strictly < 0 on `S_epv_gamma_coh`).

### 4.1 `n = 5` StimDC Arm Summary (`mean ± SEM`)

| Arm ($N, g$) | `r_gm40` | `ssim_100` | `S_epv_gamma_coh` | `comp_PV` | `chi_12_140` |
|---|---:|---:|---:|---:|---:|
| `D1_G1_Healthy` (`1.0 N, 1.0 g`) | `+0.530 ± 0.044` | `0.378 ± 0.013` | `0.247 ± 0.009` | `6.44e7 ± 4.55e6` | `1.193 ± 0.031` |
| `D1_G05_EfficacyLoss` (`1.0 N, 0.5 g`) | `+0.079 ± 0.054` | `0.237 ± 0.020` | `0.190 ± 0.012` | `1.97e7 ± 1.61e6` | `1.363 ± 0.036` |
| `D05_G1_UncompLoss` (`0.5 N, 1.0 g`) | `+0.260 ± 0.070` | `0.292 ± 0.024` | `0.177 ± 0.010` | `2.39e7 ± 1.82e6` | `1.333 ± 0.071` |
| `D05_G2_CompLoss` (`0.5 N, 2.0 g`) | `+0.616 ± 0.038` | `0.399 ± 0.010` | `0.166 ± 0.008` | `7.23e7 ± 9.17e6` | `1.100 ± 0.060` |

### 4.2 Pre-Specified Paired Contrasts (`StimDC`, `n = 5`, `df = 4`, 95% $t$-CI, Cohen's $d_z$)

| Contrast | `r_gm40` (95% CI, $d_z$) | `ssim_100` (95% CI, $d_z$) | `comp_PV` (95% CI, $d_z$) | `S_epv_gamma_coh` (95% CI, $d_z$) | `chi_12_140` (95% CI, $d_z$) |
|---|---|---|---|---|---|
| `C1_MeanCond_Effect` | **`+0.4037 [+0.3502, +0.4572]`** ($+9.37$) | **`+0.1240 [+0.0786, +0.1694]`** ($+3.39$) | **`+4.65e7 [+3.30e7, +6.00e7]`** ($+4.29$) | `+0.0233 [-0.0201, +0.0667]` ($+0.67$) | **`-0.201 [-0.250, -0.152]`** ($-5.12$) |
| `C2_Density_At_MatchedCond` | **`+0.1333 [+0.0590, +0.2076]`** ($+2.23$) | **`+0.0379 [+0.0004, +0.0753]`** ($+1.26$) | `+6.00e6 [-9.90e6, +2.19e7]` ($+0.47$) | **`-0.0467 [-0.0664, -0.0271]`** ($-2.95$) | `-0.061 [-0.184, +0.061]` ($-0.62$) |
| `C3_Uncomp_vs_Healthy` | **`-0.2704 [-0.3661, -0.1747]`** ($-3.51$) | **`-0.0861 [-0.1394, -0.0329]`** ($-2.01$) | **`-4.05e7 [-5.14e7, -2.96e7]`** ($-4.61$) | **`-0.0700 [-0.1164, -0.0236]`** ($-1.87$) | `+0.140 [-0.013, +0.293]` ($+1.14$) |
| `C4_Comp_Rescue` | **`+0.3564 [+0.2463, +0.4665]`** ($+4.02$) | **`+0.1070 [+0.0340, +0.1800]`** ($+1.82$) | **`+4.84e7 [+2.77e7, +6.92e7]`** ($+2.90$) | `-0.0112 [-0.0615, +0.0391]` ($-0.28$) | **`-0.232 [-0.324, -0.141]`** ($-3.16$) |
| `C5_Uncomp_vs_Efficacy` | **`+0.1806 [+0.0528, +0.3084]`** ($+1.75$) | **`+0.0549 [+0.0116, +0.0982]`** ($+1.57$) | `+4.12e6 [-3.48e6, +1.17e7]` ($+0.67$) | `-0.0122 [-0.0501, +0.0257]` ($-0.40$) | `-0.030 [-0.197, +0.137]` ($-0.22$) |

### 4.3 Mechanistic Separation

- **Mean conductance $N g$ governs laminar gamma organization (`C1`, `C3`, `C4`):** Halving `S_PV` cell count without synaptic compensation (`D05_G1`) collapses `comp_PV` (`-4.05e7`) and `r_gm40` (`-0.2704`); `2×` homeostatic upscaling of surviving PV outputs (`D05_G2`) fully restores `comp_PV` (`+4.84e7`), `r_gm40` (`+0.3564`), and `ssim_100` (`+0.1070`), **yet fails to restore `S_epv_gamma_coh`** (`-0.0112 [-0.0615, +0.0391]`).
- **Structural density $N$ leaves an irreducible coherence signature (`C2`):** Across matched mean conductance (`1.0` and `0.5 Ng`), reducing `S_PV` density by 50% lowers `S_epv_gamma_coh` (`-0.0467 [-0.0664, -0.0271]`, $d_z = -2.95$) while slightly increasing `r_gm40` (`+0.1333 [+0.0590, +0.2076]`) and `sup_deep_gamma_ratio` (`+0.1322 [+0.0717, +0.1928]`). Non-significant CIs denote *no detected difference*, not equivalence.

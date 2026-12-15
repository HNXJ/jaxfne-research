# Pre-Execution Addendum: P5-B — Exact Population-Sum Biophysical Cable LFP & Driving-Force Reconciliation

- **Date:** 2026-12-15
- **Repository:** `HNXJ/jaxfne-research` (`/mnt/d/repos/_jomission_clone_2`, branch `dev`)
- **Base SHA:** `3844807`
- **Hard Locks Preserved:** `seed 2026` strictly locked; `G-FIXATION-OGLO` and all omission tokens/paths strictly untouched.

---

## 1. Four Exact Forward-LFP Corrections (Zero Spectral Optimization)

1. **Exclude artificial private `2,339 Hz` background `AMPA_ext` white noise from primary biophysical LFP:** Project the 4 true local recurrent transmembrane currents `[AMPA_rec_basal, AMPA_rec_tuft, GABA_PV, GABA_SST_VIP]` onto the 32-segment Kirchhoff-conserving Rall cables (`kirchhoff_max_err < 1e-12`), while retaining `with_ext_control` as a diagnostic field.
2. **Preserve Chen 2023 pyramidal cell counts `N_E_l`:** Weight each layer's population LFP sum by `N_S = 1,513`, `N_M = 1,811`, `N_D = 1,166` instead of equal `1:1:1` layer weights.
3. **Unbiased population-sum LFP power from `M = 50` sampled cells per layer:**
   - Single-cell 4×4 CSD per layer: `S_single[l, f] = mean_m S(x_{l,m}, x_{l,m})`.
   - Mean-current 12×12 CSD across layers: `S_mean[f] = S(mean_m x, mean_m x)`.
   - Unbiased cross-cell covariance: `S_cross[l, l, f] = (M / (M - 1)) * (S_mean[l, l, f] - S_single[l, f] / M)` for `l == l'`, and `S_cross[l, l', f] = S_mean[l, l', f]` for `l != l'`.
   - Total LFP power:
     `P_indep(z, f) = sum_l N_l * mean_m diag(K_{l,m} S_single[l] K_{l,m}^H)`
     `P_coh(z, f)   = sum_{l, l'} (N_l * N_{l'} - N_l * delta_{l,l'}) * diag(Kbar_l S_cross[l, l'] Kbar_{l'}^H)`
     `P_LFP(z, f)   = max(P_indep(z, f) + P_coh(z, f), 0)`
   - Applied identically in `Module A`, `Module B` (3D Angular Probe `0..90 deg`), `Module C`, and `Module D`.
4. **Apples-to-apples biophysical current units (`pA`) in `Module E` (Vanilla Campbell Toy Model):**
   - Multiply `w_eff` (nS) by biophysical driving forces (`58 mV` AMPA, `22 mV` GABA) and exact Allen expected synaptic in-degrees onto Chen 2023 `N_{l, E}` pyramidal cells, while also recording the conductance-basis Campbell variant as a secondary reference.

---

## 2. Smoke-Test Gate (Before Full Run)
Proceed to full P5-B GPU run only if 1-seed `--smoke` shows `Module A (recurrent_only, P_total)` achieves `r_ab >= +0.50`, `r_gm40 >= +0.25`, `SSIM >= +0.20`, and `0 deg M > 90 deg M`; otherwise hand back to plan mode with exact `P_indep_only`, `P_total`, `with_ext_control`, `Module E current-unit`, and `Module E conductance-unit` diagnostics.

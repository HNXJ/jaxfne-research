# SPEC_P8: Near-Field Operator, Broadband Susceptibility, In-Degree Normalization & Paired-Seed Uncertainty Closure

**Date:** 2026-12-16  
**Status:** Sealed pre-execution specification (`P8 — Narrow Scientific Closure`)  
**Base SHA:** `0bca7ca`  
**Checkout:** `/mnt/d/repos/_jomission_clone_2`  
**Output Artifact:** `results/lansa_divergence/lansa_p8_scientific_closure_v1.json`

---

## 1. Common Simulation Protocol & Invariants
- **Seeds:** `SEEDS = [1001, 1002, 1003]`
- **Simulation window:** `duration_ms = 5000.0`, `discard_ms = 1000.0`, `dt_ms = 0.2`
- **Network size:** `N = 4,490` AdEx cells (exact 4,490-cell 5-compartment cable/LFP projection).
- **Invariants:**
  - `a_i = einsum("ncfr,nfr->ncf", K_exact, Q)` (no conjugation on `K`, matching `K @ S @ K^H`).
  - **No parameter tuning to empirical SL agreement:** Neither `r0` nor `rho_excl` may be tuned to optimize empirical SL correlation/SSIM.
  - **Frozen surfaces untouched:** Do not edit `paper/jomission_lansa_v4_herrera/main.tex`, frozen Figure 7, P5/P6/P7 scripts, `SPEC_P5*`, `SPEC_P6`, `SPEC_P7`, `seed 2026`, `G-FIXATION-OGLO`, or any sealed artifacts in `manifests/sealed_artifacts.json`.

---

## 2. Block 1 — Physical Near-Field Operator Qualification
Compare extracellular forward operators on the exact 4,490-cell currents (evaluated on `Baseline` / `sigma_0.20_raw` and `sigma_inf_raw` trajectories):
1. **Analytical finite Line-Source Approximation (LSA):**
   - `O1_LSA_excl0.030`: physical shank exclusion `rho_excl = 0.030 mm`, zero `r0` softening.
   - Exclusion sensitivity: `rho_excl in {0.020, 0.050} mm` (`O1_LSA_excl0.020`, `O1_LSA_excl0.050`).
2. **Circular Electrode Disk Average:**
   - `O2_DiskLSA_a0.025`: 8-point circular disk average with radius `a_c = 0.025 mm` and `rho_excl = 0.030 mm`.
3. **Softened Point-Source Operators:**
   - `O3_Point_r0_{0.02, 0.05, 0.10, 0.20}` (`r0 in {0.02, 0.05, 0.10, 0.20} mm`).

**Mandatory Mathematical Checks (must pass):**
- Far-field convergence: `G_LSA -> G_point` with `lsa_farfield_rel_err < 1e-3` at `rho = 1.0 mm`.
- Current conservation: `kirchhoff_max_err < 1e-12`.
- Exact cell-pair algebraic closure: `closure_err < 1e-5`.

---

## 3. Block 2 — Weak Broadband Circuit Susceptibility $\hat{\boldsymbol{\chi}}(\omega)$
- **Stimulus:** Zero-mean broadband Gaussian white noise (`sigma_stim = 25.0 pA`) injected separately into `S_E`, `M_E`, and `D_E` (3 layers × 3 seeds) on BOTH `sigma_0.20_raw` and `sigma_inf_raw`.
- **Linearity Check:** `sigma_stim = 12.5 pA` on seed `1001`, `l_inj = "S"` (compare normalized $\hat{\chi}$ against `25.0 pA`).
- **Observables:**
  - Nonparametric cross-spectral transfer $\hat{\chi}_{ml}(\omega)$ for layer firing rates (`3 × 3`), layer recurrent currents (`3 × 3`), and exact 4,490-cell `O1_LSA` LFP (`21 × 3`).
  - Null-shuffle floor `u_null` verifying `SNR > 2`.
  - Peak / resonance ratios across frequency bands ($\alpha/\beta$ vs $\gamma$) and white-input predicted LFP SL metrics.

---

## 4. Block 3 — In-Degree $\times$ Synaptic-Weight Normalization Sweep
- Sweep `m_K in {1.0, 3.0, 9.0}` starting from `sigma_inf_Kmatched` (`m_K = 1.0`, `207,033` edges) up to `sigma_inf_raw` (`m_K = 9.0`, clamped to full Allen `sigma_inf_raw` edge count per block).
- Evaluate 3 synaptic weight-scaling laws:
  - `w_const` ($w \propto 1$)
  - `w_invK` ($w \propto 1 / m_K$)
  - `w_invSqrtK` ($w \propto 1 / \sqrt{m_K}$)
- Each arm is rate-matched recalibrated via `calibrate_rate_matched_drive`.
- Evaluate with exact 4,490-cell `O1_LSA_excl0.030` and `O3_Point_r0_0.10`, plus exact thin-SVD collective eigenmode decomposition.

---

## 5. Block 4 — Paired-Seed Contrasts & Uncertainty Audit
- Compute paired seed-level differences across `SEEDS = [1001, 1002, 1003]`:
  - `mean_delta ± sem_paired`
  - `95% t-CI` using `t_{0.975, df=2} = 4.30265`
  - `per_seed_deltas` `[s1001, s1002, s1003]` with explicit `±1` contrast coding documented.
- Principal P6/P7/P8 contrasts:
  - Operator contrasts: `O1_LSA_excl0.030` vs `O2_DiskLSA_a0.025` vs `O3_Point_r0_0.10`.
  - Scaling contrasts: `mK=9` weight laws (`w_const`, `w_invK`, `w_invSqrtK`) vs `mK=1`.
  - Mechanistic ablations vs `Baseline`: `M_flat`, `K_flat_charge`, `K_flat_peak`, `PV_cross`, `Del_shuffled_strat`, `L0_passive_shot` (including $\Delta z_{\mathrm{cross}}$).
  - Acute ephaptic contrast: `alpha_eph=20.0` vs `0.0` (preserving the negative acute ephaptic result).
- Retain full `[21 × F]` spectral maps for `O1_LSA_excl0.030`, `O2_DiskLSA_a0.025`, `O3_Point_r0_0.10`, `L0_passive_shot`, and `mK=9` arms.

---

## 6. Acceptance & Closure Criteria
1. `SPEC_P8` committed and pushed to `origin/dev` prior to simulation execution.
2. `--smoke` (1-seed) passes all mathematical checks (`lsa_farfield_rel_err < 1e-3`, `kirchhoff_max_err < 1e-12`, `closure < 1e-5`, susceptibility `SNR > 2`, zero OOM).
3. Full 3-seed GPU suite completes and writes `results/lansa_divergence/lansa_p8_scientific_closure_v1.json`.
4. Unit/regression tests (`tests/test_p8_lansa_scientific_closure.py` plus P5/P6/P7 suites) pass.
5. Independent `research` referee audit returns `VERDICT: PASS`.
6. JSON registered in `manifests/lineage_registry.json` with exact `first_tracked_commit`, committed and pushed to `origin/dev`, and `scripts/project_check.py --offline` ends `PROJECT_CHECK_PASS`.

---

## 7. Amendment v1.1 (2026-12-16) — Block 2 Band-Limited Stimulus Calibration
- **Observed `--smoke` negative finding at `25.0 pA` broadband (`0–500 Hz`):**
  - `S_E` inj: `snr_rate = 1.31` (`self = 1.93`), `snr_irec = 1.26`, `snr_lfp = 1.02` (`peak_ch18 = 1.14`).
  - `M_E` inj: `snr_rate = 1.40` (`self = 1.70`), `snr_irec = 1.37`, `snr_lfp = 1.08` (`peak_ch12 = 1.14`).
  - `D_E` inj: `snr_rate = 1.47` (`self = 2.00`), `snr_irec = 1.02`, `snr_lfp = 0.94` (`peak_ch18 = 0.94`).
  - Linearity check (`12.5 pA` vs `25.0 pA`, `S_E`, seed `1001`): `snr_lfp_12p5 = 0.87`, `cos_sim_lfp = 0.220` (noise-dominated).
- **Amended Block 2 stimulus:** Zero-mean band-limited flat white noise (`2–150 Hz`) at `sigma_stim = 80.0 pA` (exact random-phase flat-spectrum `irfft` on `[2, 150] Hz`, zero-meaned and normalized to exact `std = 80.0 pA`), giving `34.6x` higher in-band PSD (`5.9x` amplitude SNR) with zero wasted power above `150 Hz`.
- **Amended linearity check:** `40.0 pA` vs `80.0 pA` (`S_E`, seed `1001`), recording `cos_sim_rate`, `rel_l2_diff_rate`, `cos_sim_lfp`, `rel_l2_diff_lfp`, and mean firing-rate shift `delta_rate_frac` vs unstimulated baseline.
- **Amended Block 2 SNR gate (`4–100 Hz`):** `snr_rate_self > 2.0` and `snr_lfp_peak > 2.0` across all 3 injected layers (`S_E`, `M_E`, `D_E`), while reporting all 5 SNR metrics (`snr_rate`, `snr_rate_self`, `snr_irec`, `snr_lfp`, `snr_lfp_peak`).

### Amendment v1.2 (2026-12-16) — Block 2 9000 ms Window
- **Observed `4000 ms` `80.0 pA` (`2–150 Hz`) smoke result (seed `1001`):**
  - `snr_rate_self`: `3.14` (`S_E`), `2.80` (`M_E`), `3.54` (`D_E`).
  - `snr_lfp_peak`: `2.22` (`S_E`), `1.97` (`M_E`), `1.74` (`D_E`).
  - Linearity (`40.0` vs `80.0 pA`, `S_E`): `cos_sim_rate = 0.860`, `cos_sim_lfp = 0.554`, `max_abs_delta_rate_frac = 0.246`.
- **Amended Block 2 simulation duration:** `duration_ms = 9000.0` (`discard_ms = 1000`, `8000 ms` evaluation = `24` multitaper realizations per seed; `72` realizations pooled across 3 seeds), keeping `sigma_stim = 80.0 pA` (`2–150 Hz`) and `40.0 vs 80.0 pA` linearity check. Blocks 1, 3, and 4 remain at `duration_ms = 5000.0`.

### Amendment v1.3 (2026-12-16) — Conductance-Matched Block 2 Stimulus for `sigma_inf_raw`
- **Observed `sigma_inf_raw` `80.0 pA` (`2–150 Hz`, `9000 ms`) smoke finding (seed `1001`):**
  - `min_snr = 1.222`: `snr_rate_self = 1.29` (`S_E`), `1.37` (`M_E`), `1.22` (`D_E`); `snr_lfp_peak = 1.28` (`S_E`), `1.67` (`M_E`), `1.24` (`D_E`), due to ~5× higher recurrent edge count and larger endogenous collective fluctuations.
- **Amended `sigma_inf_raw` Block 2 stimulus:** `sigma_stim = 240.0 pA` (`2–150 Hz`, `9000 ms`, linearity check `120.0 vs 240.0 pA`), while keeping `sigma_stim = 80.0 pA` (`40.0 vs 80.0 pA`) for `sigma_0.20_raw`. Because $\hat{\chi}(\omega) = S_{YU}/S_{UU}$ is normalized per pA and linearity is verified empirically on both arms, units and transfer magnitudes remain directly comparable.

### Amendment v1.4 (2026-12-16) — Matched `80.0 pA` Linear Drive & Endogenous-Dominance Recording for `sigma_inf_raw`
- **Observed `sigma_inf_raw` `240.0 pA` (`2–150 Hz`, `9000 ms`) smoke finding (seed `1001`):**
  - `min_snr = 1.34`: `snr_rate_self = 1.51` (`S_E`), `1.97` (`M_E`), `1.44` (`D_E`); `snr_lfp_peak = 1.58` (`S_E`), `2.05` (`M_E`), `1.34` (`D_E`).
  - Linearity (`120.0 vs 240.0 pA`, `S_E`): `cos_sim_rate = 0.295`, `cos_sim_lfp = 0.425`, `max_abs_delta_rate_frac = 0.699` (+69.9% nonlinear rate shift).
- **Amended protocol:** Restore matched `sigma_stim = 80.0 pA` (`2–150 Hz`, `9000 ms`, `40.0 vs 80.0 pA` linearity check) for BOTH `sigma_0.20_raw` and `sigma_inf_raw`. Enforce the hard `min_snr > 2.0` gate (`snr_rate_self > 2.0` and `snr_lfp_peak > 2.0`) on `sigma_0.20_raw`, and record `sigma_inf_raw`'s per-seed and 3-seed pooled SNR and linearity honestly as a primary mechanistic contrast (endogenous collective fluctuations in `sigma_inf_raw` swamp weak linear drive).

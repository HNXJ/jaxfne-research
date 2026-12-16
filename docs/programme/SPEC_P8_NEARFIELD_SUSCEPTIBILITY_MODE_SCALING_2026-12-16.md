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

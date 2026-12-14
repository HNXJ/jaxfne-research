# Pre-Execution Specification: Phase 7B Matched-Kinetics (`12/8 ms`) AMPA Surrogate Control

- **Date:** 2026-12-14
- **Goal:** `G-LANSA`
- **Status:** Pre-sealed specification (committed before simulation execution)
- **Output Artifact:** `results/lansa_divergence/lansa_phase7b_matched_kinetics_ampa_v1.json`
- **Script:** `scripts/run_lansa_phase7b_matched_kinetics_ampa.py`

## 1. Scientific Question
In `scripts/run_lansa_herrera_phase7_fable_p0_controls.py` (`results/lansa_divergence/lansa_herrera_phase7_fable_p0_v1.json`), the area-preserving AMPA kinetics arm (`A01_KineticsOnly_tau6_w0p3445`) and conductance-integral arm (`A10_ConductanceOnly_tau2_w2p903`) used `receptor_tau_ms = (tau_AMPA, 5.0, 15.0, 10.0, 2.0)` with `w_dd_scale = 1.8`. Here we test whether the dissociation between AMPA kinetics (`tau_AMPA = 6.0 ms` vs `2.0 ms`) and excitatory conductance scaling persists under matched inhibitory kinetics `(tau_PV, tau_SST, tau_VIP) = (5.0, 12.0, 8.0) ms` (`tau_ext = 2.0 ms`, `w_dd_scale = 1.8`).

## 2. Experimental Arms (Frozen Before Execution)
Both arms start from the Phase 7 `spec_h3` base (`em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)` with `_assign_orientation_and_tuning(..., like_to_like=True, rec_balance=True)`, `_with_5th_ext_slot(..., tau_ext_ms=2.0)`, `w_dd_mask` excitatory deep-to-deep weights scaled by `1.8`, and `alpha_eph = 1.0`):

1. **`A01_Matched12_8`**:
   - `receptor_tau_ms = (6.0, 5.0, 12.0, 8.0, 2.0)`
   - All excitatory (`edge_receptor == 0`) weights scaled by `area_preserving_weight_ratio_w6_over_w2` (`0.34450409857923253` from `results/lansa_divergence/lansa_herrera_phase6_kinetics_and_joint_v1.json`).
2. **`A10_Matched12_8`**:
   - `receptor_tau_ms = (2.0, 5.0, 12.0, 8.0, 2.0)`
   - All excitatory (`edge_receptor == 0`) weights scaled by `conductance_integral_ratio_R_A` (`2.9027230855136255` from `results/lansa_divergence/lansa_herrera_phase6_kinetics_and_joint_v1.json`).

## 3. Calibration, Seeds & Surrogate Protocol
- **Spontaneous Rate Calibration:** Each arm's external Poisson drive `lam_pop_hz` is calibrated independently via `_calibrate_spontaneous_rates_p6(..., alpha_eph=1.0, base_ext_hz=700.0, n_iters=6)` so baseline population firing rates match the Herrera spontaneous target under `(5.0, 12.0, 8.0) ms` inhibition.
- **Seeds & Stimulus:** `n = 8` development seeds `[0, 1, 2, 3, 4, 5, 6, 7]`, grating `C = 0.8`, `tf_hz = 2.0`, `duration_ms = 4000.0`, `discard_ms = 500.0`, `dt_ms = 0.2`.
- **Surrogates:** `20` rate-matched Poisson surrogates + `20` 25 ms spike-jitter surrogates per seed (matching Phase 7 Part 1).

## 4. Primary Estimands & Acceptance / Stop Rules
- **Primary Estimands:** `raw_D_over_S_ab`, `raw_M_over_D_gm`, `rate_norm_D_over_S_ab`, `rate_norm_M_over_D_gm`, `rate_norm_S_over_D_gm`, `jitter_norm_D_over_S_ab`, `jitter_norm_M_over_D_gm`, `band_specificity_crossover_poisson`, `excess_ab_vs_poisson_{S,M,D}`, `excess_gm_vs_poisson_{S,M,D}`, mean E firing rates, and paired 8-seed `A01_Matched12_8` vs `A10_Matched12_8` contrasts (Wilcoxon signed-rank + exact sign-flip p-values).
- **STOP Rule:** Abort before 8-seed execution if the 1-seed `--smoke` check produces NaN/Inf, zero spikes, or runaway E firing (`> 50 Hz`).
- **Reporting Rule:** Report both positive and negative results transparently without post-hoc retuning.

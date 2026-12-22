# SPEC_PROPOFOL_V7_AUTOMATA_QUAL_V1

**Programme:** `SCI-PROPOFOL-MULTISCALE`  
**Status:** SEALED BEFORE EXECUTION (OCMA Automata vote `V7_FULL_3MECH_NB_OED`, mean `93.0/100`, min `92.0/100`, 0 vetoes)  
**Data source class:** `public_preprocessed_empirical`  
**Dosing schedule provenance:** `session_metadata_schedule`  
**Dataset:** Bastos et al. (2021) eLife 10:e60824 (`ABastos/Propofol-unconscious-NHP`, 21 SUA + 21 coherence sessions; Mary: 10, MrJones: 11).  
**Split (fixed before any estimator is computed):**
- Training (`n=15`): `Mary[:7] + MrJones[:8]`
- Held-out (`n=6`): `Mary[7:] + MrJones[8:]`

**Hard boundaries:** No access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`. No raw LFP, continuous pump-flow, or human clinical claims. Historical Propofol v1–v6 receipts are immutable. Preserve all negative, null, and inconclusive results verbatim.

---

## Block 1 — Leakage-Free Observation Model, Nonstationarity & Estimand Audit

1. **Zero held-out leakage:** Split sessions into `train (n=15)` and `heldout (n=6)` **before** computing any dispersion statistic (`F_raw`, `F_detrend`, `F_local`).
2. **Three train-only dispersion estimators** (computed on exact `T = 5.001 s` on-grid unit spike counts `N = round(r * T)` with `mean(N) >= 1.0`):
   - `F_raw_train`: median `var(N) / mean(N)` across training unit-epochs (direct v6 comparator, now leakage-free).
   - `F_detrend_train`: median `var(resid) / mean(N)` after removing OLS linear trend in time within each epoch.
   - `F_local_train`: median `0.5 * nanmean((N_{t+1} - N_t)^2) / nanmean(N)` (first-difference estimator immune to slow within-epoch drift).
3. **Within-epoch nonstationarity audit (train + held-out reported separately):** per unit-epoch OLS linear slope (`Hz/min`) and fraction with `|Spearman rho(t, r)| > 0.30`.
4. **Matched Negative-Binomial silence probability:** pair overdispersed count variance (`+ F * mu / T`) with matched Negative-Binomial zero probability:
   `P_NB(N = 0 | mu = q_k T, F) = F ** (-q_k T / (F - 1))` (with smooth Poisson limit `exp(-q_k T)` as `F -> 1+`).
5. **5-cell observation comparison** (train fit, held-out `n=6` evaluation):
   - `det__sigmoid`
   - `poisson__exp`
   - `fano_raw_train__exp` (leakage-fixed v6 baseline)
   - `fano_local_train__nb` (primary corrected cell)
   - `fano_raw_train__nb` (factorial bridge isolating NB silence vs `F_local`)
6. **Reconciled held-out shape estimands:** evaluate unseen `sigma_log_r` and `r90/r50` under both `within_area_median` and `pooled_4area` definitions in awake and LOC epochs.
7. **Statistical validity & bounds:**
   - Primary paired contrast (`m=1`): `fano_local_train__nb` vs `det__sigmoid` on held-out per-session losses.
   - Report **exact `n=6` sign-flip `p_sf`** (`2^6 = 64`, minimum attainable `p_sf = 2/64 = 0.03125` two-sided), paired t-CI (95%), and session-bootstrap 95% CI (2000 resamples).
   - Secondary contrast: `fano_local_train__nb` vs `fano_raw_train__exp`.
   - Cross-animal generalization diagnostics: Mary-trained -> MrJones-heldout and MrJones-trained -> Mary-heldout loss (zero-shot transfer).
   - Report active box-bound hits for every fitted parameter.

## Block 2 — 3-Mechanism Slow-Wave Generator Discrimination

- **Seeds:** `n = 24` unseen seeds (`7201..7224`), `20,000 ms` simulation (`2,000 ms` burn-in removed), `dt_ms = 0.5 ms`, `2 Hz` FWHM Gaussian spectral smoothing, `L = 33` debiased Welch coherence, rank-1 spatial loading `w4` fitted strictly on training coherence sessions.
- **Five models:**
  1. `M0_indep`: independent cortical noise (`w_cg = 0`, `sig_sh = 0`).
  2. `M1d_ou_fast`: broadband shared OU input (`tau` in `{40, 70, 100, 150, 280} ms`).
  3. `M1c_res_input`: exogenous damped harmonic oscillator input (`f0, gamma, sig` fitted on training in-band `0.5–4 Hz` bins).
  4. `M2_endog_cort_adapt`: **zero exogenous resonant noise**. Adds slow activity-dependent cortical adaptation current `da/dt = (-a + g_a * q_e) / tau_a` (`tau_a` in `{200, 400, 800} ms`, `g_a` in `{0.05, 0.12, 0.25}`), with broadband white/fast-OU common drive only. Tests whether endogenous slow cortical adaptation produces `0.5–4 Hz` coherence.
  5. `M3_tc_feedback_loop`: **zero exogenous resonant noise**. Adds a closed-loop bidirectional thalamocortical–reticular (TC–RE) slow-wave oscillator (`tau_tc = 60 ms`, `tau_re = 90 ms`, inhibitory RE feedback with `g_tc_re`, `g_re_tc`, corticothalamic gain `g_ct`, thalamocortical projection `g_tc_c * w4`), driven only by white noise.
- **Primary contrasts (`m = 3` Holm-adjusted):**
  - `M2_endog_cort_adapt` vs `M0_indep`
  - `M3_tc_feedback_loop` vs `M0_indep`
  - `M3_tc_feedback_loop` vs `M1c_res_input`
- Report both **session-bootstrap 95% CIs** (`n=6` held-out sessions) AND **exact `n=6` sign-flip `p_sf`** on per-session in-band RMSE differences (`0.5–4 Hz`), plus `r_pair_slow`.

## Block 3 — Dosing Predictions, 4-Parameter FIM & Optimal Experimental Design (`P7`)

- **Parameter vector (4D):** `theta = (ec50, hill_n, g_tonic_max, k_e0_per_min)` centered at the primary corrected train fit (`fano_local_train__nb`).
- **Protocols (`P1..P6` + novel `P7`):**
  - `P1_bolus_2p5`: 2.5 mg/kg bolus over 30 s.
  - `P2_low_inf_0p15`: 0.15 mg/kg/min for 60 min.
  - `P3_std_inf_0p25`: 0.25 mg/kg/min for 60 min.
  - `P4_high_inf_0p40`: 0.40 mg/kg/min for 60 min.
  - `P5_eisen_load_maint`: 0.40 (30 min) -> 0.20 (30 min) -> 0.
  - `P6_two_step_ramp`: 0.10 (20 min) -> 0.30 (20 min) -> 0.50 (20 min) -> 0.
  - `P7_OED_bolus_pause_ramp`: 2.0 mg/kg bolus (30 s) -> 8 min pause -> 0.12 mg/kg/min (15 min) -> 10 min pause -> 0.45 mg/kg/min (20 min) -> recovery.
- **Exact Jacobian & FIM:** `J = jax.jacfwd(obs_vec)(theta)` where `obs_vec` samples cortical suppression trajectory every 60 s over 90 min. Compute normalized FIM `F = J_norm.T @ J_norm` (`J_norm = J * theta`), `logdet(F)`, `cond(F)`, `lam_min(F)`, `tr(F^-1)`.
- **Uncertainty propagation:** `B = 30` converged session-bootstrap refits (training sessions resampled with replacement) propagated through `P1..P7`. Tag each protocol as `INTERPOLATION` (peak `Ce <= max(Ce_train_p95)`) or `EXTRAPOLATION`.

## Block 4 — Engine Compatibility, Numerical Convergence & Null Controls

1. **PK integrator convergence:** `expm` vs `rk4` across `dt in {1, 5, 30} s` on `P5_eisen_load_maint` (Mary 6.6 kg); report max absolute `Ce` error and exact mass-balance residual (`< 1e-14` required for `expm`).
2. **Quadrature convergence:** `GH-15` (`n_iter=20`) vs `GH-31` (`n_iter=60`) on `fano_local_train__nb` mean rate, silence, and CV across `Ce in [0, 12] ug/mL`.
3. **SDE timestep convergence:** `dt_ms = 0.5` vs `dt_ms = 0.25 ms` on `M3_tc_feedback_loop` slow-band (`0.5–4 Hz`) coherence (paired seeds).
4. **Null control:** `sigma_loc = 0.0` (zero shared drive) produces exact zero coherence difference (`|delta_coh| < 1e-12`).

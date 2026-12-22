# SPEC_PROPOFOL_V8_AUTOMATA_QUAL_V1

**Programme:** `SCI-PROPOFOL-MULTISCALE`  
**Status:** SEALED BEFORE EXECUTION (OCMA Automata panel vote `V8_ENDOG_BANDPASS_XANIMAL_OED`, zero vetoes)  
**Data source class:** `public_preprocessed_empirical`  
**Dosing schedule provenance:** `session_metadata_schedule`  
**Dataset:** Bastos et al. (2021) eLife 10:e60824 (21 SUA + 21 coherence sessions; Mary: 10, MrJones: 11).  
**Split (fixed before any estimator is computed):**
- Training (`n=15`): `Mary[:7] + MrJones[:8]`
- Held-out (`n=6`): `Mary[7:] + MrJones[8:]`
- Train-only local Fano (`fano_local_train__nb`): reused strictly from training split (`F_local = 2.068175720847897`).

**Hard boundaries:** Public preprocessed empirical data only; zero access to private recordings. Historical v1–v7 receipts remain immutable. Preserve all negative, null, and inconclusive results verbatim. Push `origin/dev` ONLY (never `origin/main`, no external email send).

---

## Block 1 — Endogenous 1.8 Hz Bandpass Mechanism & Shared-Drive vs TC Feedback Discrimination

1. **Analytical eigenvalue audit:** Compute exact linear Jacobian eigenvalues, natural frequency `f_0`, damping `gamma`, and quality factor `Q = pi * f_0 / (1000 * gamma)` for:
   - v7 `M3_tc_feedback_loop` (verifying overdamped low-pass `Q < 1/sqrt(2)`),
   - underdamped endogenous cortical exc-adapt (`M4`),
   - underdamped endogenous TC–RE rebound (`M5a` / `M5b`, `Q > 1.5` from pure white noise, zero exogenous resonant oscillator).
2. **5-model ladder** (`cal_seeds = (8101, 8102)` tuned strictly on training coherence `tr_c`; evaluated on `n=24` unseen seeds `8201..8224`, `20,000 ms` with `2,000 ms` burn-in, `dt_ms = 0.5 ms`, `2 Hz` FWHM Gaussian smoothing, `L = 33` debiased Welch, train-fitted `w4`):
   - `M0_indep`: independent cortical noise (`w_cg = 0, sig = 0`).
   - `M1c_exog_res`: exogenous damped harmonic oscillator benchmark (`f0, gamma, sig` fitted on training).
   - `M4_endog_cort_exc_adapt`: purely cortical recurrent excitation + slow adaptation (`da/dt = (-a + g_a * q_e) / tau_a`) coupled ONLY via structural `W_CORT_BASE`, **zero shared thalamic drive, zero exogenous resonant oscillator**.
   - `M5a_endog_tc_openloop`: open-loop endogenous 2-variable TC–RE rebound oscillator `(x_tc, h_re)` with propofol-dependent T-current rebound positive self-feedback `alpha_T * occ` + slow RE inhibitory feedback (`tau_tc, tau_re`), driven ONLY by white noise, projecting to cortex via `w4`, `g_ct = 0`.
   - `M5b_endog_tc_closedloop`: bidirectional closed-loop endogenous TC–RE rebound oscillator identical to `M5a` except `g_ct > 0` cortical feedback closing the loop, driven ONLY by white noise, zero exogenous resonant oscillator.
3. **Observables on held-out `n=6` sessions:** `inband_rmse_seedavg`, `inband_rmse_session_ci95`, `per_session_inband_rmse`, `delta_slow_mean`, `r_pair_slow`, `tetrad_ratio`, `peak_freq_hz` (argmax in `0.2–4.0 Hz`), and **`bandpass_prominence_ratio = mean(dcoh[1.4..2.0 Hz]) / mean(dcoh[0.2..0.4 Hz])`** (empirical held-out value reported alongside; `< 1.0` = low-pass, `> 1.0` = genuine bandpass peak).
4. **Primary `m=3` Holm contrasts** (`exact_sign_flip_p`, `p_holm_m3`, `session_boot_ci95`, `paired_t_ci95`): `M5b_minus_M0`, `M5b_minus_M4`, `M5b_minus_M5a` (plus secondary `M5b_minus_M1c`).
5. **Exact numerical controls on `M5b`:** paired Brownian-path SDE convergence (`dt = 0.5 vs 0.25 ms`, `n=2` seeds) and exact matched-PRNG zero-drive null (`occ=0, sig=0`, `< 1e-14`).

## Block 2 — Causal Decomposition of Asymmetric Cross-Animal Generalization (`Mary ↔ MrJones`)

1. **2A Residual breakdown of v7 baseline:** decompose MSE by observable (`rate`, `silence`, `CV`) and epoch (`awake [-900,-300]`, `transition (-300,120)`, `loc [120,900]`) for `Mary→MrJones`, `MrJones→Mary`, and pooled held-out `Mary[7:10]` vs `MrJones[8:11]`.
2. **2B Causal per-session pre-drug awake anchoring:** solve each session's own `h_base_4` strictly from its pre-drug awake window `[-900, -300] s` (zero drug/LOC leakage). Re-fit `fano_local_train__nb` on pooled train (`n=15`), `Mary[:7]`, and `MrJones[:8]`; evaluate strictly OOS on pooled held-out (`n=6`), `Mary → MrJones` (`n=3`), and `MrJones → Mary` (`n=3`). Compare causal-anchored vs v7 global-`h_base_4` via exact `n=6` paired sign-flip `p_sf`.
3. **2C Allometric PK scaling ablation:** repeat causal-anchored fit across `allometric_exp in {0.0, 0.25, 0.50}`, reporting pooled OOS, `M→J`, `J→M`, `ec50_M`, `ec50_J`, and `ec50_M / ec50_J`.
4. **2D One-scalar `EC50` transfer diagnostic:** hold source `(hill_n, g_tonic_max, sigma_h, k_e0)` fixed and allow only target `EC50` to vary, quantifying how much cross-animal error is explained by a single sensitivity scalar.

## Block 3 — PK/PD Identifiability Profiles & Provably D-Optimal Robust `P7b` OED

1. **3A Exact 1D profile-loss curves** (`ec50` in `[1.0..8.0]`, `hill_n` in `[1.2..5.0]`, `g_tonic_max` in `[0.8..7.0]`, `k_e0` in `{0.05, 0.10, 0.20, 0.456, 0.80}`) under causal-anchored `fano_local_train__nb`, plus 4-param normalized FIM eigenspectrum and top/bottom eigenvectors.
2. **3B Constrained D-optimal protocol synthesis (`P7b_dopt_6seg`):** optimize a 6-segment piecewise-constant infusion (`10 min` segments over `0–60 min`, `0 <= u_k <= 0.60 mg/kg/min`, `60–90 min` recovery) maximizing normalized 4-param `logdet F(theta)` via multi-start optimization on `jax.jacfwd` FIM, constrained strictly inside `INTERPOLATION` (`peak Ce <= train_ce_p95`).
3. **3C Cross-ridge robustness & `B=30` bootstrap:** evaluate `P1..P6`, v7 `P7`, and `P7b_dopt_6seg` at **BOTH** `k_e0 = 0.05 min^-1` (fit) AND `k_e0 = 0.456 min^-1` (literature), reporting `logdet F`, `cond(F)`, `lam_min(F)`, `peak Ce`, `INTERPOLATION/EXTRAPOLATION`, and `B=30` bootstrap suppression CI for `P7b`.

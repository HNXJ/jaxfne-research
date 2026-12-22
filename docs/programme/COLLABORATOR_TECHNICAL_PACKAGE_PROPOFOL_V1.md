# Collaborator Technical Package — Multiscale Propofol (`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1`)

**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**
**Prepared for:** Jason Sherfey, André Bastos, and Earl Miller Lab (upon owner approval)
**From:** HN (`HNXJ/jaxfne-research`)
**Baseline Engine:** Read-only `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372`

---

## 1. Established Findings (Verified & Reproducible Now)
- **Exact PK conservation & bug repair:** Restoring volume-ratio factors ($V_j/V_i$) eliminated the concentration-coordinate mass-balance error (`2.03e-3 -> 3.23e-19 L/s` column-sum norm; `1677.2 -> 0.0245 mg` / `97.6% -> 0.058%` max mass-balance error).
- **Reconciled Soplata (2017) TC–RE:** Eliminated prototype `k3_p`/`v_t_re` bugs that caused spurious awake firing (`1.16 Hz` → canonical silent `0.0 Hz`; `10.5 Hz` alpha peak, `alpha_frac = 0.781` at `spm=2`).
- **Rigorous preservation of Liang (2015) negative result:** Permutation entropy remained flat across awake/LOC/recovery under all 5 controls (bandpass, embedding/sampling, noise sweep, and 2nd-order synaptic PSPs `0.939/0.945/0.932` raw).
- **Physical observation separation:** Kirchhoff-conserved thalamic dipoles (`net_current_nA == 0`) are strictly separated from cortical neural-mass dipole proxies inside spherical-leadfield scalp EEG (`Parseval error < 1e-13`).
- **Clean-room executable notebook & OED integration:** `notebooks/propofol_multiscale_workflow.ipynb` (read-only receipt inspection) executes cleanly from an isolated temp CWD (`scripts/verify_propofol_notebook.py`), and reusable Fisher OED ranks IV dosing protocols (`P1..P6`) using a reduced smooth proxy with zero duplicated infrastructure.

## 2. Exploratory Predictions (Literature-Constrained, NOT Primary-Data Fits)
- **Staged `NHP1` summary calibration & held-out `NHP2` check:** `NHP1` dev-seed optimization point estimate `tau_ratio = 1.998x` (8-seed `nhp1_calibrated_summary = 2.755 ± 0.538x`); strictly held-out `NHP2` 4-seed `M5` ablation `2.33 ± 0.52x` (`2.33–2.41x` across all ablations; 8-seed `nhp2_heldout_summary = 2.393 ± 0.481x`).
- **7-mechanism dissection:** Cortical $\mathrm{GABA_A}$ drives slowing (`30.57 -> 69.16 ms`); mean rate/slowing alone cannot distinguish dynamic TC feedback from matched-DC (`d_rate = +0.022 Hz`, `d_tau = +0.001`).
- **Open-loop biophysical TC vs matched-DC (`propofol_lane_a_audit_and_dynamic_tc_v1.json`):** Mean firing rate (`1.587` vs `1.586 Hz`) and `VAR(1)` slowing (`96.8` vs `96.1 ms`) are indistinguishable, whereas **Tort PAC Modulation Index is `1.73×` higher** with precomputed biophysical TC drive (`0.01247` vs `0.00722`).
- **Scalp EEG provenance separation:** Kirchhoff-conserved thalamic dipole power (`3.72e-23 V^2`) is **`3.70e8×` smaller** than cortical neural-mass proxy dipole power (`1.37e-14 V^2`), with Parseval error `4.36e-16`.
- **Reusable propofol IV protocol OED (`P1..P6`, reduced proxy):** `P4_repeated_pulsed` is the top single protocol (`logdet_F = 33.05`, `11.8×` better `lam_min` than `P1_single_bolus`), and `(P2_slow_infusion, P4_repeated_pulsed)` wins both D- and A-optimality (`36.17` / `0.0120`).
- **6 IV dosing protocols (`P1..P6`):** Matched-total-dose fast infusion yields `3.42×` higher peak $C_e$ than slow infusion (`P5/P2`); `P6` shows `t_LOC = 1.0 min` vs `t_ROC = 81.5 min` under propagated PK/PD uncertainty. *(No human clinical dosing or monkey-to-human translation claims.)*

## 3. Missing Empirical Evidence & Blocked Gates
- **Primary-data blocker (request item `J8` in traceability matrix):** Raw continuous macaque LFP/MUA/spikes, pump logs, per-session LOC/ROC timestamps, and plasma propofol assays are absent locally and unavailable publicly. See **`docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md`** for the prioritized 7-item request.
- **Ready-to-run intake infrastructure:** `jomission/propofol_primary_data.py` enforces a strict firewall rejecting `"literature_summary"`, disjoint `session_id`/`animal_id` splits, and no mixed source classes; verified end-to-end on synthetic schema mock sessions.

## 4. Separate Five-Axis Assessment

| Axis | Assessment | Rationale |
|---|---|---|
| **Scientific validity** | **Strong (component) / Conditional (empirical)** | Exact conservation, canonical TC, strict OOS/firewall, honest negatives. |
| **Evidential strength** | **Moderate (literature-constrained)** | No primary macaque recordings yet; cross-paper summary pairing flagged explicitly. |
| **Established contribution** | **High diagnostic & engineering value** | Repaired 97.6% PK bug, awake TC bug, PE dissection, reusable OED & EEG provenance. |
| **Communication** | **Ready for owner review** | 5 clean figures, verified clean-CWD notebook, LaTeX update package, traceability matrix. |
| **Request coverage** | **Noncompensatory: Complete Fulfillment NOT CLOSED — `J8` & `J7` (empirical) remain `BLOCKED_ON_PRIMARY_DATA`; `J4` & `J6` preserve negative results** | See `TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`. |

## 5. Final Closure Controls & Reproducibility Update
- **5-seed closed-loop TC–NMM vs surrogates (`propofol_final_closure_controls_v1.json`):** Exact bit-for-bit open-loop replay (`0.0`), FFT phase-shuffle (`5.68e-14`), IAAFT (`0.086` PSD err), matched-DC, and NMM-only. **Honest negative revision:** the earlier single-seed `1.73x` open-loop PAC difference does **not** hold across 5 independent seeds (`0/4` paired 95% CIs exclude zero at either `gain=0.06` or `0.25`). Thalamic peak shifts cleanly (`10.67 -> 11.07 Hz` at `0.06`; `12.00 Hz` at `0.25`).
- **Population size (`N_TC = N_RE in {10, 20, 50}`, 5 seeds):** Stable (`TC rate 22.45–22.80 Hz`, `peak 11.0–11.1 Hz`, `alpha coh 0.172–0.175`, `PAC 0.0102–0.0117`).
- **EEG exact factorization:** Raw `8.33e8 = 3.21e5 (dipole scale) x 2.60e3 (depth 7 vs 2 cm)` (`rel_err = 4.29e-16`), `V * sigma` spread `1.91e-16`, `P * sigma^2` spread `9.23e-16`; `4.79e3` coherent / `2.30e6` incoherent thalamic cells needed for `1%` of cortical proxy RMS.
- **Full reproduction & fresh independent agent:** `scripts/run_propofol_full_reproduction.py` + `notebooks/propofol_full_reproduction.ipynb` verified by fresh executor (`12/12` invariants PASS in `10.5s`, `0` human dependencies; caught & fixed `dt=30 s -> 1 s` PK RK4 bug).
- **Compiled manuscript & supplement:** `paper/jomission_propofol_multiscale/{main.pdf,supplement.pdf}` (`8p` + `2p`, 0 errors/warnings/overfull, non-clinical draft banner).
- **Primary-data spec:** `docs/programme/SPEC_PROPOFOL_PRIMARY_CALIBRATION_V1.md` + `validate_essential_vs_optional_coverage` (`ready_for_empirical_fit == False` for synthetic).

## 6. Public Empirical Calibration & Minimal Residual Request
- **Acquired & qualified (outside git at `/mnt/f/propofol_public_data/`):** `ABastos/Propofol-unconscious-NHP@0f758828` (21 SUA + 21 DBS-cohort coherence MATLAB v7.3 HDF5 files; `public_preprocessed_empirical`, `session_metadata_schedule`), `johntauber/propofol_sensory@6f232f1e` (code/pickles/figs only), Eisen Zenodo `11167883` (`CC-BY-4.0`, code/submitit `.pkl` only). NeuroTycho `PF` host (`134.160.174.77`) unreachable (timeout HTTP:80/HTTPS:443; main mirror HTTP 404). DANDI `001285` excluded (human EEG).
- **Real empirical calibration (`propofol_empirical_calibration_v1.json`):** Part A (`Mary → MrJones` zero-shot: `RMSE=2.233 Hz, r=0.713, R²=0.425`), Part B (`MrJones → Mary` zero-shot: `RMSE=2.318 Hz, r=0.771, R²=0.468`), Part C (`70/30` chronological: `RMSE=2.160 Hz, r=0.876, R²=0.598`, **full Fisher rank `6/6`, `cond=25,764`** — `84×` better than literature summary `2.17e6`).
- **Two empirical model defects exposed:** (1) silencing floor `-3.9 dB` pred vs `-9.7..-11.0 dB` obs (`hill_n` at bound `5.0`); (2) 21-session slow-wave (`0.5–4 Hz`) coherence surge `Δ=+0.095±0.016` obs vs `+0.0007` NMM. On held-out cortical mean rates, `M2_nmm_only` (`LOC RMSE=1.489 Hz`) slightly beats all thalamic models (`M5=1.570 Hz`).
- **Shrunk residual request (7 → 4 items):** See `docs/programme/RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md`.

## 7. v2 Residual-Driven Mechanistic Discovery & Workflow Benchmark
- **Silencing floor repaired (`propofol_v2_mechanistic_discovery_v1.json`, `grad_err=3.67e-10`):** Extrasynaptic tonic `GABA_A` (`E_Cl=-75 mV`) + reversal scaling + non-degenerate interneuron drive (`i_drive_i=4.0 mV`) improves held-out `R²` across all 3 partitions: Part A `0.425 → 0.619`, Part B `0.468 → 0.572`, Part C `0.598 → 0.757` (`-9.66 dB` vs `-10.47 dB` obs).
- **DBS audit & `M0–M4` ladder:** `0/21` awake DBS trials; slow-wave `Δ = +0.0948` (full) vs `+0.0947` (pre-DBS). Shared slow OU (`M1`) matches slow-wave magnitude (`+0.1078`); `M4` closed-loop TC–RE wins joint SSE (`613.60`), AIC, and pair RMSE (`0.1113`), while `M0` wins BIC (`643.38`).
- **Converged `B=50` bootstrap, 1D profile likelihood & 3-way `P1–P6` dosing (`propofol_v2_bootstrap_and_dosing_v1.json`):** `50/50` converged (`median_pg=3.34e-7`); `EC50` identifiable (`PL95=[5.062, 5.552]`), `λ_max^add` flat (`[0.050, 3.000]`). PK/schedule dominates `P1/P2/P4` (`98%/92%/63%`), parameter uncertainty dominates `P3/P5/P6` (`87%/91%/61%`), structural `0–5%` (`3–5%` on `P3/P5/P6`).
- **3-arm workflow benchmark (`propofol_v2_agentic_workflow_comparison_v1.json`):** Arm 1 (`RMSE=2.925 Hz, R²=0.263, 0/9`) → Arm 2 (`2.160 Hz, 0.598, 3/9`) → Arm 3 (`1.681 Hz, 0.757, 9/9`); unmeasured LLM/API costs recorded explicitly as `"unknown"`.

## 8. v3 Extended Diagnostics & Referee Qualifications (Opus 5.6 Synthesis)
- **Honest v2 caveats:** PL `n_obs=4260` correlated bins understates uncertainty; `v2 cond=2.37e8`; `0/8` paired 5-seed `M0–M4` contrasts exclude zero; `P1` bolus reaches LOC in `0/50` bootstrap / `4/27` PK members.
- **New discoveries (`propofol_v3_slowwave_and_identifiability_v1.json`):** Area-label ordering differs across sessions (`[vlPFC,FEF,7b,CPB]` vs `[vlPFC,FEF,CPB,7b]`); disjoint post-DBS minus pre-DBS slow coh. is null (`+0.0012`, CI `[-0.0025,+0.0050]`); 42-bin narrowband peak at `1.80 Hz` (`+0.1155`, `p=0.0005`); tetrad ratio `2.324×`; `r_slow=+0.057` vs `r_alpha=+0.698`; per-unit silence `0.033→0.377` / CV `0.968→1.338`; `k_e0` widened-box interior min `0.08 min^-1`; Soplata `G4` gate **`4/36 PASS`** (`g_B=0.04`, `1.00 Hz`, `slow_frac=0.484`).

## 9. v4 Joint Mechanistic Empirical Qualification (`propofol_v4_joint_empirical_qual_v1.json`)
- **Area harmonization & recovery coverage:** `10/21` Mary coherence sessions transposed (strict permutation assertion; animal-confounded descriptive `r_slow: +0.057 → +0.819`, CI `[+0.023, +0.980]`; `r_alpha: +0.698 → +0.314`, `[-0.668, +0.897]`). Canonical SUA order preserved (`FiringRate_calc_Figure1_LOC.m:19-45`; `unitInfo` absent). `0/21` ROC/drug-offset in `[-900, +1200] s` (all recovery/offset predictions are model extrapolation). `0` public Cx–Th coherence files (`533` nonzero DBS arousal trials, `423` wake-positive).
- **Heterogeneous cortical suppression (`S0–S3`, `n_iter=20`):** `S1` selected by parsimony (`ho_loss=3.646`, `strict_oos=3.476`, `R²=0.760`, CV RMSE `0.577` vs `S0 10.561/1.269`; `S2` fails at `λ_add=4.0`; `S1 ≡ S3`). Tonic and phasic `GABA_A` remain algebraically confounded in steady state; `sigma_h=14.0 mV` hits upper bound.
- **Active 6-model slow-wave ladder (`M0–M5`, `L=33` debiased Welch, 6 unseen seeds):** `M3/M4/M5` thalamus active (`mat_sd=0.0524/0.0214/0.0214`, `M5 core_sd=0.1676`, debiased Cx–Th `0.0363/0.0476/0.0476`); baseline `GABA_B=0.04` constant (indirect recruitment only, not direct propofol target). `M0` wins 42-bin RMSE (`0.0635±0.0112`); `M1` overshoots `5.5×` (`0.2842±0.0246`); `M4 − M3` includes zero (`+0.0008 [-0.0023, +0.0039]`).
- **Identifiability & extrapolation map:** `40/40` converged bootstrap (`6/6` point estimates inside `[q05, q95]`; 2D interior subspace `ec50`, `g_tonic_max`; `hill_n`, `λ_add`, `sigma_h`, `k_e0` pinned at box bounds). `P1` (`-0.34 dB`, `0/40` PD, `0/27` PK) conditional on `k_e0=0.050 min⁻¹`; `P6` recovery tagged `EXTRAPOLATION`; illustrative 4-way shares carry *assumed* `σ=0.85 dB` observation noise.

## 10. v5 Poisson Observation Model & Calibrated 1.80 Hz Resonant Generator (`propofol_v5_poisson_obs_and_slowwave_v1.json`)
- **Parameter-free 5 s Poisson obs model:** Drops strict OOS loss `3.443 → 2.991` (`-13.1%`), pulls `σ_h` (`14.00 → 9.95 mV`) and `n_H` (`5.00 → 3.64`) into interior minima, and fixes `P1` under literature `k_e0=0.456 min⁻¹` (`6.80 µg/mL, -14.43 dB, LOC=True`, `n_H=3.08`; OOS loss `4.210`).
- **Calibrated slow-wave generators (12 unseen seeds):** `M1c_resonant_1p8hz` (`σ=0.20`) reduces held-out 42-bin RMSE `0.0627 → 0.0540` (`diff=-0.0086`, 95% CI `[-0.0179, +0.0007]`, includes zero), matches `ΔSW=+0.0785` (vs `+0.095` empirical), and brings tetrad ratio from `27.19` (`M0`) to `2.85` (vs `1.786` held-out empirical).

## 11. v6 Opus 5.6 Adversarial Falsifiers (`propofol_v6_opus_falsifiers_v1.json`)
- **2×3 obs factorial (`T=5.001 s`, `F=3.31`):** Variance term drives loss drop (`det→poisson: 3.741→3.208`); `fano__exp` matches unseen awake `σ_log r = 1.047` (emp `1.060`) at `σ_h=8.34 mV`.
- **Lag pre-test (`B1/B2`):** `b_latency = +0.847 ± 0.130` (2/21 clamped at `+600 s`); unclamped `v6b` (`[-600, +1200] s`, `0/21` at bounds) sharpens `b_latency = +0.975 ± 0.139` (`R²=0.938`), proving `k_e0=0.05` is an LOC-alignment artifact (withdrawn). Unbounded per-animal `k_e0` profile is flat (`0.05..0.80 min⁻¹`), while `k_e0 ≥ 0.456` recovers `P1` LOC (`-10.88 dB`).
- **Non-peeked slow-wave generator (`2 Hz` smooth, `n=30` unseen seeds, training-fitted `w4`):** `M1c_res_fit` (`f0=1.60 Hz, Q=2.51, σ=0.25`) hits `ib_rmse=0.0132 [0.0088, 0.0208]`, `ΔSW=+0.0855`, `r_sw=+0.842`, beating `M1d_ou_fast` (`-0.0250 [-0.0380, -0.0105]`), `M0_indep` (`-0.0833`), `0.5×f0` (`-0.0248`), and `2×f0` (`-0.0889`) — **5/5 session-bootstrap 95% CIs exclude zero**. Equalized in-band power (`v6b` `C4`, `rel_err=0.00`, `σ_OU=0.324`) equalizes tetrads (`1.20` vs `1.10`) and widens `M1c`'s RMSE win (`0.0132` vs `0.0893`, `Δ=-0.0761 [-0.0897, -0.0601]`).

## 12. v7 OCMA Automata Qualification (`propofol_v7_automata_qual_v1.json` + `propofol_v7_block4_exact_checks_v1.json`)
- **Leakage-free obs & NB silence (`SPEC_PROPOFOL_V7_AUTOMATA_QUAL_V1.md`, Automata vote `93.0/100`):** Train-only `F_raw=3.363`, `F_detrend=2.469`, `F_local=2.068` (held-out diagnostic `3.156/1.980`, never used in fit). Nonstationarity audit: `96.0%` train / `93.0%` held-out LOC unit-epochs have `|Spearman rho| > 0.30` (median slope `-0.080 Hz/min`). Matched NB silence (`fano_local_train__nb`: `3.144 [1.638, 4.545]`) beats `fano_raw_train__exp` (`3.579`, `p_sf=0.03125`, `6/6`) and `fano_raw_train__nb` (`3.168`, isolating NB silence `-0.411`, `p_sf=0.03125`), and improves directionally over `det__sigmoid` (`3.741`, `Δ=-0.597`, boot CI `[-1.097, -0.148]`, `t`-CI `[-1.248, +0.055]`, `p_sf=0.0625`). Cross-animal transfer remains asymmetric (`M→J=2.260`, `J→M=9.600`); `k_e0=0.05` stays at lower bound.
- **3-mechanism slow-wave ladder (`n=24` unseen seeds, `2 Hz` smooth):** `M0_indep` (`0.0980`), `M1c_res_input` (`0.0499`, `r_sw=+0.728`), `M3_tc_feedback_loop` (closed-loop TC–RE, zero res osc: `0.0477`, `r_sw=+0.734`, beats `M1c` `p_sf=0.03125`), `M1d_ou_fast` (`0.0336`, `r_sw=+0.741`), and `M2_endog_cort_adapt` (shared broadband OU + cortical adaptation: `0.0299`, `ΔSW=+0.0930`, `r_sw=+0.746`). **Two caveats:** `M2` is monotonically low-pass (peaks at `0.2 Hz`, `+0.163`, not `1.8 Hz`), and `M2_adapt_only_no_shared` (`n=4` seeds) collapses to `ΔSW=-0.0105`. All 3 `m=3` Holm contrasts sit at discrete floor `p_Holm=0.09375` (`6/64=3/32`).
- **4-param JAX `jacfwd` FIM & `P7` OED (`B=30` bootstrap):** All 7 protocols are `INTERPOLATION` (`train_ce_p95=7.54 µg/mL`). `P3` (`logdet=17.30, cond=2.4e3`) and `P5` (`17.01, 1.5e3`) slightly edge `P7_OED_bolus_pause_ramp` (`16.84, 2.6e3, -15.45 dB [-16.19, -14.44]`); `P1` is uninformative (`-6.36, 1.1e7`).
- **Exact Block 4b verification:** `(K+3)×(K+3)` PK mass balance `1.41e-14` (`1 s`) / `1.56e-15` (`30 s`); `expm` vs `rk4` `2.42e-10` (`1 s`); `GH-15` vs `GH-31` `3.30e-5 Hz`; paired-Brownian `M3` SDE refinement mean `6.09e-5` (max `1.2e-3`); matched-PRNG zero-drive null (`occ=0, σ=0`) exact `0.00e+00` (`occ_loc, σ=0`: `0.0092`).
- **Draft email reply:** `docs/programme/EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V7.md` (**DRAFT — DO NOT SEND**).

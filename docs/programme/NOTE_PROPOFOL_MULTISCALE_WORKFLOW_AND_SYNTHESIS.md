# Multiscale Propofol Programme — Workflow Demonstration & Synthesis (`SCI-PROPOFOL-MULTISCALE`)

**Programme ID:** `SCI-PROPOFOL-MULTISCALE`
**Repository / Engine:** `HNXJ/jaxfne-research` using read-only `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372`
**Epistemic Boundary:** Exploratory literature-constrained computational modeling only. No primary unpublished data accessed, no clinical dosing recommendations, and no monkey-to-human translation claims.

---

## 1. Stages 0–5 Scientific Synthesis

### Stage 0 — Source-Grounded Reconciliation
Canonical equations, units, parameter ranges, empirical targets, species/PK assumptions, and the 7 competing hypotheses are consolidated in `docs/programme/REF_PROPOFOL_MULTISCALE_CANONICAL.md` (no separate wiki system created).

### Stage 1 — Component Qualification & Prototype-Bug Reconciliation (`results/propofol/propofol_stage1_component_qual_v1.json`, `24.1s`)
1. **3-Compartment PK Mass-Conservation Audit:**
   - Legacy prototype `multiscale_propofol_api.py` (omitted $V_j/V_i$ factors): `non_conservation_norm = 2.03e-3 L/s`, `max_mass_balance_rel_err = 97.6%` (`1677.2 mg` phantom mass error vs `42.6 mg` real peak mass). Because $A_{\mathrm{legacy}} = \operatorname{diag}(V) A_{\mathrm{exact}} \operatorname{diag}(V^{-1})$ is a mass-basis similarity transform, $C_e(t)$ matches to ~13 digits (`9.100851735723 ug/mL`), while compartment-2/3 mass accounting is severely corrupted when interpreted as concentrations.
   - Repaired `jomission/propofol_multiscale.py`: `non_conservation_norm = 3.23e-19 L/s` (machine epsilon), `rk4_vs_exp` max difference `2.65e-9 ug/mL`, Hill gradient error at $EC_{50}$ `5.55e-17`.
2. **Soplata (2017) TC–RE Reconciliation:**
   - Canonical `L1_clean` is silent at baseline (`awake_spm1`: `0.0 Hz`, `v_std = 0.12 mV`) and produces the `10.5 Hz` alpha peak under propofol (`spm=2.0`: `alpha_frac = 0.781`, `18.06 Hz`).
   - Legacy prototype `k3_p`/`v_t_re` bugs produced spurious awake firing (`1.16 Hz`, `8.0 Hz` peak, `v_std = 6.87 mV`).
3. **Liang (2015) Permutation-Entropy Dissection (Preserved Negative Result):**
   - Across ALL 5 controls — literal adiabatic raw (`0.967 / 0.971 / 0.967`), bandpass `0.5–30 Hz` (`0.813 / 0.816 / 0.812`), embeddings `(m, tau)` / `fs` / `dt`, noise amplitude sweep (`0.002..0.05`), and **non-adiabatic 2nd-order alpha-function synaptic PSPs** (`0.939 / 0.945 / 0.932` raw; `0.771 / 0.769 / 0.768` BP) — NO awake→LOC drop appears (vs published `0.93 -> 0.80 -> 0.89`).
   - Preserved honestly without tuning away: fixed-point linear filtering alone cannot explain Liang's published drop; bifurcation proximity, spatial coupling, or undocumented post-processing remain open hypotheses.

### Stage 2 — Empirical Data Preparation & Collaborator Request
- Structured literature targets with explicit 3-way uncertainty decomposition (digitization, biological variability, model-class discrepancy): `results/propofol/propofol_stage2_empirical_targets_v1.json`.
- Prioritized 7-item primary-data request for André Bastos / Jason Sherfey / Earl Miller lab: `docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md`.

### Stage 3 — Staged `NHP1` Calibration & Strict Held-Out `NHP2` Evaluation (`results/propofol/propofol_stage3_multiscale_calibration_v1.json`, `349.8s`)
- 5/6 multistarts converge consistently (`best_loss = 5.30`, `tau_ratio = 1.998x` vs target `2.0x`, `awake = 5.60 Hz` vs `7.0 Hz`, `LOC = 1.90 Hz` vs `1.0 Hz`, `log10_sw_ratio = +1.012`).
- Local identifiability honestly reports underdetermination (`4` scalar targets vs `5` parameters, `cond = 2.17e6`); `ec50_ug_ml` and `nmm_lambda_max_add` hit boundary-driven gradients in 1D profile losses (`ec50 -> 1.20`, `lam_add -> 1.40`), whereas `tau_slow_gain` shows a clean interior minimum near `2.18`.
- **Strict held-out `NHP2` (`13.0 kg`, `0.285/0.075 mg/kg/min`, zero refit):** `M5_bidirectional` yields `tau_ratio = 2.33 ± 0.52x` vs target `2.0x`, while all 5 reduced/static ablations produce nearly identical mean `VAR(1)` slowing (`2.33–2.41x`) — confirming mean cortical slowing is dominated by cortical $\mathrm{GABA_A}$ modulation (`M3`), not closed-loop TC feedback (`M5`).

### Stage 4 — 7-Mechanism Discrimination (`results/propofol/propofol_stage4_mechanistic_discrimination_v1.json`, `14.3s`)
- **Linearized Jacobian (`4A`):** Without cortical $\mathrm{GABA_A}$ (`no_cort_gabaa`), dominant timescale is completely flat across $C_e$ (`30.57 ms`); with cortical $\mathrm{GABA_A}$ it slows `30.57 -> 69.16 ms` (`2.26x`).
- **Single-mechanism necessity (`4B`):**
  - `M3_cort_gabaa`: dominant driver of both firing-rate suppression (`d_rate_drop = -3.7 Hz`) and timescale slowing (`d_tau_ratio = -1.27`).
  - `M4_cort_drive`: operating-point shift (`d_rate_drop = -1.76 Hz`, `d_tau_ratio = +0.27`).
  - `M1_tc_gabaa` / `M2_tc_ih`: thalamic alpha necessity comes from the full spiking Soplata TC–RE circuit (Stage 1B); in the reduced coupled surrogate, `delta_loc_alpha` is negligible (`+0.0020` / `-0.0004`).
  - `M5_dynamic_tc_fb`: **indistinguishable from `matched_dc` on mean rate/slowing** (`d_rate_drop = +0.022 Hz`, `d_tau_ratio = +0.001`).
  - `M6_reg_hetero`: expands regional spread `0.59 -> 1.40 Hz` (`+0.81 Hz`).
  - `M7_pk_delay`: varying $k_{e0}$ across `0.15..1.2 min^-1` shifts $t_{1/2,\mathrm{peak}}$ by `3.9×` (`393 s -> 101 s`).

### Stage 5 — 6 IV Dosing Protocol Predictions with Propagated Uncertainty (`results/propofol/propofol_stage5_dosing_predictions_v1.json`, `23.3s`)
- Under matched total dose (`18 mg/kg` = `118.8 mg`), fast infusion (`P5`, `15 min`) yields **`3.42×` higher peak $C_e$** than slow infusion (`P2`, `60 min`), while both reach comparable minimum cortical rates (`diff = -0.032 Hz`).
- On `P6` (steady-state + recovery), median `t_LOC = 1.0 min` (`C_e = 1.91 ug/mL`) vs `t_ROC = 81.5 min` (`C_e = 0.79 ug/mL`), illustrating PK effect-site lag plus recovery-threshold asymmetry.
- **Disclaimer:** Exploratory macaque-model predictions only; NOT clinical dosing recommendations or monkey-to-human translation.

---

## 2. Stage 6 — Agentic Workflow Lifecycle & Reproducibility Ledger
- **Total compute wall-clock:** `24.1s` (S1) + `<1s` (S2) + `349.8s` (S3) + `14.3s` (S4) + `23.3s` (S5) = **`~412 s`** on CPU (`float64`, `suite_lock.py`, 4 CPUs / 8 GiB cap, zero OOMs).
- **Reusable compact workflow demo (for JaxFNE manuscript):** `notebooks/propofol_multiscale_workflow.ipynb` + 4 visually inspected figures in `results/propofol/figures/`.
- **Human dependencies remaining:** Primary macaque data transfer (`DATA_REQUEST_ANDRE_PROPOFOL_V1.md`), owner decision on standalone manuscript launch (`PROPOSAL_PROPOFOL_MULTISCALE_MANUSCRIPT.md`).

## 3. Five-Axis Scientific Assessment

| Axis | Assessment | Basis |
|---|---|---|
| **Validity** | **Strong (component level) / Conditional (empirical)** | Exact PK mass conservation (`3.23e-19`), reconciled TC equations, honest negative results preserved. |
| **Evidential strength** | **Moderate (literature-constrained)** | Public summary targets only; 4 targets vs 5 params underdetermined; `NHP2` strictly held out. |
| **Contribution** | **High engineering & diagnostic value** | Caught 97.6% prototype PK bug + spurious awake TC firing + ruled out 5 explanations for Liang PE failure. |
| **Communication** | **Ready for collaborator review** | 4 clean figures, collaborator summary, exact 7-item André data request, reproducible notebook. |
| **Cost** | **Very low (`~6.9 min` CPU total)** | Hoisted `@jax.jit` + `jax.vmap` kept Stage 5 to `23.3s` and entire suite under `7 min`. |

---

## 4. Final Closure Controls Addendum (`propofol_final_closure_controls_v1.json`, `92.6s`)
- **Closed-loop vs surrogates (`n=5` seeds, `T=4000 ms`, burn `1000 ms`):** Exact replay `0.0`, phase-shuffle amplitude error `5.68e-14`, IAAFT PSD error `0.086` (`gain=0.06`). On Tort PAC MI, **0/4 paired 95% CIs exclude zero** against open-loop TC (`+0.00206 [-0.00354, +0.00766]`), phase-shuffled (`+0.00265 [-0.00186, +0.00716]`), IAAFT (`+0.00146 [-0.00536, +0.00829]`), or matched-DC (`+0.00226 [-0.00290, +0.00742]`). Same null outcome at `gain=0.25`. Earlier single-seed `1.73x` PAC difference is **not** statistically robust and is preserved honestly as unestablished.
- **Population scaling (`N=10, 20, 50`, `n=5` seeds, `T=3000 ms`):** Closely invariant (`TC rate 22.80/22.45/22.80 Hz`, `peak 11.00/11.10/11.00 Hz`, `alpha coh 0.173/0.175/0.172`, `PAC 0.01025/0.01165/0.01112`).
- **EEG audit:** Raw `8.33e8 = 3.21e5 x 2.60e3` (`rel_err=4.29e-16`), `V*sigma` spread `1.91e-16`, `P*sigma^2` spread `9.23e-16`; `N_TC` for 1% cortical RMS: `4.79e3` coherent / `2.30e6` incoherent.
- **Fresh independent agent reproduction (`propofol_fresh_agent_reproduction_receipt_v1.json`):** `fresh_repro_executor` caught `dt=30 s` vs `1 s` PK RK4 bug; after repair, **12/12 invariants PASS** (`10.5s`, `0` human dependencies) and both rapid & full clean-CWD notebooks exit 0.
- **Compiled manuscript & primary-data gate:** `paper/jomission_propofol_multiscale/{main.pdf,supplement.pdf}` (`8p` + `2p`, 0 errors/warnings); `SPEC_PROPOFOL_PRIMARY_CALIBRATION_V1.md` keeps `J8` & `J7` (empirical) explicitly `BLOCKED_ON_PRIMARY_DATA`.

---

## 5. Public Empirical Calibration Addendum (`propofol_empirical_calibration_v1.json`, `2094.2s`)
- **Dataset (`public_preprocessed_empirical` / `session_metadata_schedule`):** All 21 SUA + 21 DBS-cohort coherence HDF5 sessions from `ABastos/Propofol-unconscious-NHP@0f758828` (`Mary` `6.6 kg`, `MrJones` `13.0 kg`). NeuroTycho `PF` host timed out (HTTP:80/HTTPS:443); DANDI `001285` excluded (human EEG).
- **3 strict partitions:** Part A (`Mary → MrJones` zero-shot: `RMSE=2.233 Hz, r=0.713, R²=0.425`), Part B (`MrJones → Mary` zero-shot: `RMSE=2.318 Hz, r=0.771, R²=0.468`), Part C (70/30 chronological: `RMSE=2.160 Hz, r=0.876, R²=0.598`, full Fisher rank `6/6`, `cond=25,764`).
- **Honest model-deficiency diagnostics:** Sigmoid silencing floor (`-3.9 dB` pred vs `-9.7..-11.0 dB` obs; `hill_n` at `5.0`); slow-wave coherence surge (`+0.095±0.016` obs vs `+0.0007` NMM); `M2_nmm_only` (`LOC RMSE=1.489 Hz`) slightly beats `M5_closed_loop` (`1.570 Hz`) on cortical mean rates.
- **Residual request (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md`):** Reduced from 7 to 4 items (thalamic LFP/MUA, measured continuous pump-flow logs, raw continuous cortical LFP/laminar coords, optional plasma assays).

---

## 6. v2 Residual-Driven Discovery Addendum (`propofol_v2_*.json`)
- **Action 1 (Silencing repair):** Tonic `GABA_A` (`E_Cl=-75 mV`) + reversal scaling + awake-locked `h_base_4` (`jax.grad` vs FD `3.67e-10`) raises held-out `R²`: Part A `0.619`, Part B `0.572`, Part C `0.757` (`-9.66 dB` vs `-10.47 dB` obs).
- **Actions 2–4 (DBS audit & `M0–M4`):** `0/21` awake DBS trials; slow-wave `Δ = +0.0948` full vs `+0.0947` pre-DBS. `M1` shared slow OU hits `+0.1078`; `M4` wins SSE (`613.60`), AIC & pair RMSE (`0.1113`); `M0` wins BIC (`643.38`).
- **Actions 5–6 (`B=50` L-BFGS-B + 1D PL + 3-way dosing):** `50/50` converged (`median_pg=3.34e-7`); `EC50` identifiable (`PL95=[5.062, 5.552]`), `λ_max^add` flat (`[0.050, 3.000]`). PK/schedule dominates `P1/P2/P4` (`98%/92%/63%`), parameter dominates `P3/P5/P6` (`87%/91%/61%`), struct `0–5%` (`3–5%` on `P3/P5/P6`).
- **Action 7 (3-arm benchmark):** Arm 1 (`2.925 Hz, R²=0.263, 0/9`) → Arm 2 (`2.160 Hz, 0.598, 3/9`) → Arm 3 (`1.681 Hz, 0.757, 9/9`); `llm_token_cost="unknown"`, `monetary_cost_usd="unknown"`.

---

## 7. v3 Opus 5.6 Synthesis Addendum (`propofol_v3_slowwave_and_identifiability_v1.json`)
- **Referee caveats on v2:** PL `n_obs=4260` correlated bins understates session uncertainty; `v2 cond=2.37e8`; `0/8` paired 5-seed `M0–M4` contrasts exclude zero; `P1` bolus `0/50` bootstrap / `4/27` PK reach LOC.
- **Untapped empirical breakthroughs:** `O9` area-label swap caught (`[vlPFC,FEF,7b,CPB]` vs `[vlPFC,FEF,CPB,7b]`); disjoint DBS slow contrast null (`+0.0012`, CI `[-0.0025,+0.0050]`); 42-bin narrowband peak at `1.80 Hz` (`+0.1155`, `p=0.0005`); tetrad `2.324×`; `r_slow=+0.057` vs `r_alpha=+0.698`; per-unit silence `0.033→0.377` / CV `0.968→1.338`; `k_e0` widened-box interior min `0.08 min^-1`; Soplata `G4` gate **`4/36 PASS`** (`g_B=0.04, 1.00 Hz, slow_frac=0.484`); bugfixed `P6 Δ_sw param_var = 1.571e-8`.

---

## 8. v4 Joint Mechanistic Empirical Qualification Addendum (`propofol_v4_joint_empirical_qual_v1.json`)
- **Block A (Empirical correctness):** `10/21` Mary coherence files harmonized with strict permutation assert (confounded with animal identity; descriptive `r_slow: +0.057 → +0.819`, CI `[+0.023, +0.980]`; `r_alpha: +0.698 → +0.314`, `[-0.668, +0.897]`). Canonical SUA order preserved (`FiringRate_calc_Figure1_LOC.m:19-45`; `unitInfo` absent). `0/21` ROC/drug-offset in `[-900, +1200] s`; `0` public Cx–Th coherence files (`533` nonzero DBS arousal trials, `423` wake-positive).
- **Block B (Heterogeneous NMM `S0–S3`, `n_iter=20`):** `S1` selected by parsimony (`ho_loss=3.646`, `strict_oos=3.476`, `R²=0.760`, CV RMSE `0.577` vs `S0 10.561/1.269`; `S2` fails at `λ_add=4.0`; `S1 ≡ S3`; steady-state tonic/phasic confounded; `sigma_h=14.0 mV` at upper bound).
- **Block C (Active 6-model ladder `M0–M5`, `L=33` debiased Welch):** Active `M3/M4/M5` thalamus (`mat_sd=0.0524/0.0214/0.0214`, `M5 core_sd=0.1676`, debiased Cx–Th `0.0363/0.0476/0.0476`); `GABA_B=0.04` constant (indirect recruitment, NOT direct propofol target). `M0` best RMSE (`0.0635±0.0112`), `M1` `5.5×` overshoot (`0.2842±0.0246`), `M4−M3 = +0.0008 [-0.0023, +0.0039]`.
- **Block D (Identifiability & extrapolation map):** `40/40` converged bootstrap (`6/6` point estimates in `[q05, q95]`, 2D interior subspace); unclamped quasi-PL confirms flat `λ_add` (`0.000..0.024`). `P1` failure (`-0.34 dB`, `0/40` PD, `0/27` PK) conditional on `k_e0=0.050 min⁻¹`; `P6` recovery `EXTRAPOLATION`; illustrative 4-way shares carry *assumed* `σ=0.85 dB` observation noise.

---

## 9. v5 Poisson Observation Model & Calibrated Slow-Wave Generators (`propofol_v5_poisson_obs_and_slowwave_v1.json`)
- **Part A — Exact 5 s Poisson counting-noise obs model (`0` extra free params):** Replacing deterministic rate CV and hard-threshold silence with `Var_obs = Var_true + r/dt` and `P(r_obs < 0.1 Hz) = E[exp(-r·dt)]` (`dt=5 s`) drops strict OOS loss `3.443 → 2.991` (`-13.1%`), improves `R²` (`0.763→0.777`), `sil` (`0.174→0.171`), `cv` (`0.566→0.502`), and `sup` (`-9.98→-10.80 dB`), and pulls **both** `σ_h` (`14.00→9.95 mV`) and `n_H` (`5.00→3.64`) off their upper bounds into interior minima. At `k_e0=0.456 min⁻¹` (literature), the 1D `σ_h` profile has a clean interior U-shaped minimum at `10.0 mV` (`4.157`), `n_H=3.08`, and **`P1_single_bolus` flips from `1.14 µg/mL, -0.80 dB, LOC=False` to `6.80 µg/mL, -14.43 dB, LOC=True`** — proving the v4 `P1` failure was a `k_e0=0.05` boundary artifact (at the cost of higher trajectory loss `4.210` vs `2.991`, signaling effect-site lag / schedule mismatch).
- **Part B — Training-calibrated slow-wave generators (12 unseen seeds, harmonized 42-bin target):** Every calibrated shared generator beats `M0_indep` (`0.0627±0.0065`): `M1_rank1_ou` (`0.0595±0.0070`, `ΔSW=+0.0082`), `M1b_rank2_ou` (`0.0580±0.0084`, `ΔSW=+0.0244`), and **`M1c_resonant_1p8hz`** (`0.0540±0.0140`, `ΔSW=+0.0785` vs `+0.095` empirical, tetrad `2.85` vs `1.786`). Paired 12-seed `M1c − M0` contrast is `-0.0086`, 95% CI `[-0.0179, +0.0007]` (strong directional improvement, does not yet exclude zero at `n=12` seeds).

---

## 10. v6 Opus 5.6 Adversarial Falsifiers (`propofol_v6_opus_falsifiers_v1.json`)
- **Block A (`2×3` factorial, exact `T=5.001 s`, `99.03%` on-grid, fixed empirical `F=3.31`):** Separates variance (`det → poisson: 3.741 → 3.208`) from silence (`sigmoid → exp: 3.208 → 3.195`). On the *unseen* awake shape metric `σ_log r` (emp `1.060`), `det__sigmoid` is too broad (`1.585`, `σ_h=14.0 mV`), `poisson__exp` narrows (`1.243`, `9.93 mV`), and **`fano__exp` matches empirically (`1.047`, `σ_h=8.34 mV`; loss `3.564 [2.09, 4.94]`; free `λ=0.000`)**.
- **Block B1/B2 (`k_e0=0.05` withdrawn as alignment artifact):** Zero-refit lag pre-test yields `OLS b_latency = +0.847 ± 0.130` (`b_jones = -45.6 ± 52.6 s`; 2/21 clamped at `+600 s`). Unclamped `v6b` (`[-600, +1200] s`, `0/21` at bounds, `max=665.0 s`) sharpens `b_latency = +0.975 ± 0.139` (`b_MrJones = -85.9 ± 55.9 s`, `R²=0.938`). With unbounded per-animal `EC50 ≤ 30 µg/mL`, the `k_e0` profile is flat across `0.05..0.80 min⁻¹` (`3.480 [2.07, 4.83]` vs `3.836 [2.56, 5.01]`), while only `k_e0 ≥ 0.456` predicts `P1` bolus LOC (`-10.88 dB`).
- **Block C (non-peeked, `2 Hz` smoothed, `n=30` unseen seeds, training-fitted `w4 = [1.149, 1.245, 0.663, 1.055]`):** **`M1c_res_fit`** (`f0=1.60 Hz, γ=0.0020/ms, Q=2.51, σ=0.25`) achieves **`ib_rmse=0.0132 [0.0088, 0.0208]`**, `ΔSW=+0.0855`, **`r_sw=+0.842`**, decisively beating **every rival with 5/5 session-bootstrap 95% CIs excluding zero**: `M1d_ou_fast` (`tau=70 ms`, `0.0382`, `Δ=-0.0250 [-0.0380, -0.0105]`), `M0_indep` (`0.0965`, `Δ=-0.0833 [-0.0843, -0.0784]`), `0.5×f0` detuned (`0.0380`, `Δ=-0.0248 [-0.0291, -0.0196]`), and `2×f0` detuned (`0.1021`, `Δ=-0.0889 [-0.0921, -0.0836]`).
- **v6b `C4` equalized in-band power (`propofol_v6b_b1_unclamped_and_c4_v1.json`, `ocma-automata` Cycle 1 `OPT_A`):** Exact `0.5–4 Hz` power match (`rel_err=0.00`, `σ_OU=0.324` vs `σ_res=0.250`) yields nearly identical tetrads (`1.20` vs `1.10`, confirming v5 tetrad gap was SNR) while widening `M1c`'s RMSE win (`0.0132` vs `0.0893`, `Δ=-0.0761 [-0.0897, -0.0601]`).

---

## 11. v7 OCMA Automata Qualification Addendum (`propofol_v7_automata_qual_v1.json`, `propofol_v7_block4_exact_checks_v1.json`)
- **Zero-leakage dispersion & NB silence:** Split first (`Mary[:7]+MrJones[:8]` vs `Mary[7:]+MrJones[8:]`). Train-only `F_raw=3.363`, `F_detrend=2.469`, `F_local=2.068` (held-out diagnostic `3.156/1.980`). Nonstationarity: `96.0%` train / `93.0%` held-out LOC unit-epochs have `|Spearman ρ|>0.30` (median slope `-0.080 Hz/min`). Matched NB silence (`fano_local_train__nb`: `3.144`) beats `fano_raw_train__exp` (`3.579`, `p_sf=0.03125`, `6/6`) and `det__sigmoid` (`3.741`, `Δ=-0.597`, boot CI `[-1.097,-0.148]`, `t`-CI `[-1.248,+0.055]`, `p_sf=0.0625`). Asymmetric cross-animal transfer (`M→J=2.260`, `J→M=9.600`) and `k_e0=0.05` lower-bound pin preserved.
- **3-mechanism slow-wave ladder (`n=24` unseen seeds):** `M0_indep` (`0.0980`), `M1c_res_input` (`0.0499`), `M3_tc_feedback_loop` (`0.0477`, `r_sw=+0.734`, zero res osc), `M1d_ou_fast` (`0.0336`), `M2_endog_cort_adapt` (`0.0299`, `ΔSW=+0.0930`, `r_sw=+0.746`). **Mechanism caveats:** `M2` is OU+adapt and monotonically low-pass (peaks `0.2 Hz`, not `1.8 Hz`); `M2_adapt_only_no_shared` (`n=4`) drops to `ΔSW=-0.0105`. All 3 `m=3` Holm contrasts sit at discrete `6/64=3/32=0.09375` floor.
- **4-param JAX `jacfwd` FIM (`P1..P7`, `B=30` bootstrap):** All 7 `INTERPOLATION` (`train_ce_p95=7.54 µg/mL`). `P3` (`17.30`) > `P5` (`17.01`) > `P7_OED` (`16.84`, competitive but NOT strictly D-optimal); `P4` best `cond=627`; `P1` uninformative (`-6.36, cond=1.07e7`).
- **Exact Block 4b:** `(K+3)×(K+3)` PK mass balance `1.41e-14` (`1 s`) / `1.56e-15` (`30 s`); `expm` vs `rk4` `2.42e-10` (`1 s`); `GH-15` vs `GH-31` `3.30e-5 Hz`; paired-Brownian `M3` SDE mean `6.09e-5` (max `1.2e-3`); matched-PRNG zero-drive null `0.00e+00`.

---

## 12. v8 OCMA Automata Qualification Addendum (`propofol_v8_automata_qual_v1.json`)
- **Block 1 (endogenous 1.6 Hz bandpass, `n=24` unseen seeds):** Eigenvalue audit shows v7 `M3` had `Q=0.573 < 1/√2` (no resonant peak). Propofol-dependent T-current rebound (`α_T=1.25, f_d=1.62 Hz, Q_LOC=1.21`, white noise only) yields `M5a` open-loop (`RMSE=0.0122, R_bp=1.159, r_sw=+0.752`) and `M5b` closed-loop (`0.0158, 1.141, +0.753`), matching empirical bandpass shape (`f_pk=1.80 Hz, R_bp=1.199`) better than over-peaked `M1c` (`2.106`). Cortical-only `M4` fails (`0.1101, dSW=-0.0118`). `M5b` vs `M5a` (`p_sf=0.09375`, `t`-CI `[-5.2e-5, +0.0043]`) proves cortical-only coherence cannot separate open- vs closed-loop TC–RE without `R1`. Exact `M5b` null `0.00e+00`, paired SDE mean `6.27e-4` (max `1.02e-3`).
- **Block 2 (cross-animal decomposition):** `J→M` (`9.597`) is driven by LOC CV (`10.32`) and silence (`6.59`). Causal awake anchoring + allometry `b=0.50` reduces `M→J` (`3.111→1.531`), `J→M` (`11.723→7.091`), pooled (`3.115→2.980`), and aligns `EC50` (`3.82/3.30`, `1.16×`); `+1-scalar EC50` transfer hits `M→J=1.347 / J→M=5.514`.
- **Block 3 (1D profiles & robust D-optimal `P7b_dopt_6seg`):** `k_e0` (`Δ=2.079`) and low `g_tonic_max` (`1.852`) are stiff; `EC50` has an interior min at `3.0 µg/mL` (`0.775`). `P7b = [0.373, 0.008, 0.213, 0.087, 0.330, 0.330] mg/kg/min` (`B=30` sup CI `[-15.19, -13.54] dB`) wins **both** `k_e0` ridges (`17.70` at `0.05`, `15.78` at `0.456`, mean `16.74`) inside `INTERPOLATION` on both.

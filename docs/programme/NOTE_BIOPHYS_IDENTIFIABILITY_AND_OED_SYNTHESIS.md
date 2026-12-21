# NOTE — Biophysical Identifiability and Optimal Experimental Design Synthesis (`SCI-BIOPHYS-IDENT-OED-1`)

**Date:** 2026-12-21  
**Programme Spec:** `docs/programme/SPEC_BIOPHYS_IDENTIFIABILITY_AND_OED.md`  
**Engine Provenance:** `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372` (`JAX_ENABLE_X64=1`, CPU)  
**Research Baseline:** `HNXJ/jaxfne-research@dev@0f3bf070cd88fab5e6b9c31314677246d5730fde`  
**Receipts:**
- Block 1 v1: `results/biophysics/biophys_block1_inverse_qual_v1.json` (`1491.86 s`)
- Block 1b (LM): `results/biophysics/biophys_block1b_event_lm_crlb_v1.json` (`286.80 s`)
- Block 2 (OED): `results/biophysics/biophys_block2_oed_v1.json` (`404.20 s`)
- Block 3 (Practical/Multiscale): `results/biophysics/biophys_block3_practical_multiscale_v1.json` (`82.87 s`)

**Firewalls Preserved:** Dev seeds strictly `9301..9699`. Zero held seeds (`2026`, `7201..7212`, `7301..7312`, `8301..8312`), zero protected empirical data, `SPEC_ASPB_SCP_P1_CONFIRMATORY.md` untouched (`sha256: 6ff4c7a11de7b71414063b06e3d378b273f1b272104d41b7f25282e8123f7b50`).

---

## 1. Established Actionable Experimental Principles

1. **Separate parameter identification from competing-mechanism falsification (Block 2):**
   - For **global AdEx parameter recovery**, pair two smooth subthreshold/hyperpolarizing steps with one gentle ramp (`D_per_energy_optimal`: `S1_sub_step, S2_hyper_step, S4_ramp`). It achieves **`6.64%`** mean parameter error (`10/10` Stage-2 activation, `11.82e6 pA²·ms` energy) — **`5.0×` more accurate** than `D_optimal` (`33.01%`, `7/10`) and **`2.4×` more accurate** than `Conventional_steps` (`16.15%`, `9/10`).
   - For **model discrimination (AdEx vs EIF)**, follow up with high-rate adapting bursts and chirp (`D_optimal`/`T_optimal_among_evaluated`: `S3_supra_step, S5_double_pulse, S7_chirp`), achieving **`T_sep = 163,816.3`** — **`8.1×` higher** whitened separation than `D_per_energy_optimal` (`20,274.3`) among the 5 unique evaluated batteries.
2. **Full local Fisher rank does not imply global hybrid recoverability (Blocks 1 & 1b):**
   - Even with exact `integrator="exp"`, `substep_events=True`, and dynamic-index `jax.jacfwd` Levenberg–Marquardt, discrete `-58 mV` reset cliffs induce local minima along the spike-grid lattice, inflating 20-seed empirical SDs to **`10.5×–29.4×`** the local Fisher CRLB (`emp_SD/CRLB`).
3. **Timing beats rates, and subthreshold features stabilize adaptation (Block 3B):**
   - Rate-only summaries (`M1`, `m=3`) are structurally rank-deficient (`rank=3/6`). Just **12 interpolated spike times** (`M2`) achieve full rank (`6/6`, `cond=311.8`). Smooth clipped voltage alone (`M3`, `m=600`) achieves the best conditioning (`cond=114.8`).
4. **Trial-averaged broadband OU input can improve local conditioning (Block 3C):**
   - Under `R=16` CRN trial averaging (`ou_step(..., exact=True)`), increasing background OU noise from `0` to `80 pA` improves single-protocol Fisher conditioning from **`5,597.9 -> 342.8`** (`max_CRLB: 300.7% -> 62.3%`) via persistent excitation across the spike-initiation manifold.
5. **Beware the aggregation fallacy under parameter heterogeneity (Block 3C):**
   - Fitting a homogeneous AdEx cell to a `N=16` heterogeneous population yields **`0.00%`** bias at `CV=0.00`, `5.81%` max bias at `CV=0.10` (`loss=2.97`), and **`104.70%` max bias** at `CV=0.25` despite a deceptively *lower* fit loss (`0.39`).
6. **Targeted E/I perturbations rescue aggregate LFP circuit inference (Block 3D):**
   - In a 6-parameter adaptive 2-population E–I circuit (`wEE, wEI, wIE, wII, bE, tauwE`), adding targeted E/I perturbations reduces 5-seed recovery error **`2.8×`** with LFP-proxy observation alone (`C1: 50.91% -> C3: 18.08%`) and **`11.0×`** when combined with population rates (`C4: 4.62%`, `cond=83.7`).

---

## 2. Quantitative Results by Block

### Block 1 v1 & 1b — AdEx Inverse Problem Qualification
- **Slice discontinuity diagnostics (`biophys_block1_inverse_qual_v1.json`):**
  - `param_a_nS`: `max_jump` drops `10.79 -> 0.74` (`14.5×`, `smooth_vr`); monotonic basin width grows `0.15 -> 0.2375` (`smooth_vr`) / **`0.45`** (`matched_wass`).
  - `param_b_pA`: `max_jump` drops `13.25 -> 1.91` (`6.9×`, `smooth_vr`); basin width grows `0.0875 -> 0.225` (`smooth_vr`) / **`0.325`** (`matched_wass`).
- **Matched AdEx vs EIF (`H2_pulse_train`, Block 1 v1, 5 dev seeds `9311–9315`):**
  - `v_rmse`: `4.517 mV` (AdEx) vs `5.797 mV` (EIF); `matched_dist`: **`9.026 ms`** vs **`55.348 ms`**; `AIC`: **`25,401.8`** vs **`34,199.4`**.
- **20-seed CRLB calibration (`P4`, dev seeds `9401–9420`, `±15%` perturbation):**
  - Block 1 v1 (`L-BFGS-B`): `s1_conv=3/20`, `s2_act=11/20`, `s2_conv=2/20` (`17/20` Stage-1 non-converged; `multistart_comparison` records `14` `"ABNORMAL: "` Wolfe line-search messages); `sd_over_crlb` = `5.10×–37.59×`.
  - Block 1b (dynamic-index `jacfwd` LM): `s2_act=18/20`, `s2_conv=13/20` (`5.2×` faster); `sd_over_crlb` across all 20 seeds = `10.46×–29.35×` (`gL 14.11% vs 0.48%`, `C 9.35% vs 0.46%`, `a 82.58% vs 4.50%`, `b 11.15% vs 0.58%`, `tauw 17.56% vs 1.68%`, `Delta 30.43% vs 1.64%`).

### Block 2 — Exhaustive Admissible OED (`C(8,3) = 56`, all full rank)

| Design | Protocols | `D` | `E` ($\lambda_{\min}$) | `cond` | Energy ($\text{pA}^2\text{ms}$) | `T_sep` | 10-seed Mean Err | `s2` Act. | `H2` Dist (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Conventional_steps` | `S1_sub, S2_hyper, S3_supra` | 9.891 | 164.2 | 249.1 | `1.73e7` | 54,024.0 | 16.15% | 9/10 | 2.70 |
| `P4_baseline` | `S1_sub, S3_supra, S7_chirp` | 10.470 | 364.4 | 184.2 | `3.15e7` | 97,384.8 | 20.45% | 10/10 | 0.90 |
| `D_optimal` / `T_optimal` | `S3_supra, S5_dp, S7_chirp` | **11.013** | 506.6 | 172.8 | `4.37e7` | **163,816.3** | 33.01% | 7/10 | 4.14 |
| `E_optimal` / `A_optimal` | `S5_dp, S6_sin, S7_chirp` | 10.793 | **585.9** | **95.4** | `4.14e7` | 127,794.1 | 26.59% | 5/10 | 9.33 |
| `D_per_energy_optimal` | `S1_sub, S2_hyper, S4_ramp` | 8.263 | 42.8 | 124.2 | **`1.18e7`** | 20,274.3 | **6.64%** | **10/10** | 1.13 |

### Block 3 — Practical, Stochastic, Heterogeneous & Circuit-Level Identifiability
- **3A Noise & sampling (`D_optimal`):** Noise `(0.2 mV, 0.1 ms)` -> `(3.0 mV, 1.0 ms)` scales `max_crlb` smoothly `1.96% -> 23.96%` (`cond` stays `171.0–175.0`). Coarsening voltage sampling `dt_obs: 0.2 -> 5.0 ms` (`m: 2928 -> 131`) raises `max_crlb` only `2.77% -> 6.20%` (`cond: 172.0 -> 217.6`).
- **3B Modalities:** `M1_rates_only` (`m=3`, rank `3/6`, `cond=∞`), `M2_spike_times_only` (`m=12`, rank `6/6`, `cond=311.8`), `M3_voltage_clipped_only` (`m=600`, rank `6/6`, `cond=114.8`), `M4_voltage_plus_spikes` (`m=596`, rank `6/6`, `cond=172.8`), `M5_agg_fI_and_adapt` (`m=8`, rank `6/6`, `cond=234.9`), `M6_spikes_plus_passive` (`m=14`, rank `6/6`, `cond=310.7`).
- **3C OU stochasticity (`R=16` CRN):** `sigma_OU = 0 / 15 / 40 / 80 pA` yields `mean_trial_var = 0 / 1.36 / 2.49 / 3.30`, `cond = 5597.9 / 2455.2 / 961.2 / 342.8`, `max_crlb = 300.7% / 228.1% / 112.9% / 62.3%`.
- **3C Heterogeneity (`N=16`):** `CV = 0.00 / 0.10 / 0.25` yields `max_abs_bias = 0.00% / 5.81% / 104.70%` (`fit_loss = 0.00 / 2.97 / 0.39`; at `CV=0.25`, `gL_nS` hits `+104.70%` while `b_pA`, `tauw_ms`, and `Delta_mV` saturate at the `-80.0%` lower bound).
- **3D 2-population adaptive E–I circuit:** `C1_lfp_proxy_single` (`cond=630.3`, 5-seed err `50.91%`), `C2_rates_single` (`cond=108.3`), `C3_lfp_targeted_pert` (`cond=561.5`, err `18.08%`), `C4_rates_targeted_pert` (`cond=83.7`, err **`4.62%`**).

---

## 3. Separate Evaluation Dimensions

- **Scientific Validity:** High. Uses exact exponential integration, substep threshold-crossing interpolation, exact OU transitions, analytical Fisher Jacobians (`jax.jacfwd`), explicit physical admissibility assertions, independent held-out protocols, and honest reporting of solver failures and negative CRLB calibration.
- **Evidential Strength:** Strong within the controlled synthetic AdEx and 2-population rate-circuit testbeds (`56/56` exhaustive OED enumeration, `20`-seed CRLB, `10`-seed OED validation, `R=16` CRN OU sweep, `5`-seed circuit recovery). Not yet validated on wet-lab intracellular recordings or full spiking multi-area networks.
- **Established Contribution:** Actionable two-phase experimental design rule (energy-optimal smooth+ramp battery for global parameter recovery; burst+chirp battery for mechanism falsification), quantitative characterization of the local-Fisher vs global-hybrid gap, modality sufficiency matrix, heterogeneity aggregation warning, and targeted-perturbation circuit rescue.
- **Total Resource Cost:** `2,265.7 s` (`37.8 min`) total CPU wall-clock across all four blocks (`1491.9 + 286.8 + 404.2 + 82.9 s`), peak live RAM `< 2 GiB` after JIT hoisting (`suite_lock.py`, 4 CPUs, zero GPU used).

---

## 4. Negative Results & Open Limitations

- **Negative result 1:** SciPy `L-BFGS-B` strong Wolfe line search yields `17/20` non-converged Stage-1 CRLB runs (`14` explicit `"ABNORMAL: "` terminations logged in `multistart_comparison`) even on smooth clipped-voltage + multi-scale kernel objectives.
- **Negative result 2:** Dynamic-index `jax.jacfwd` LM improves convergence (`2/20 -> 13/20`) and speed (`5.2×`) but still settles in reset-cliff local minima on raw full-voltage residuals (`emp_SD/CRLB = 10.5×–29.4×`).
- **Negative result 3:** Classical Fisher `D`-/`E`-optimal 3-trial designs (`3` heavily spiking trials) degrade actual global recovery (`26.6%–33.0%` error) compared to energy-optimal smooth+ramp designs (`6.64%`).
- **Negative result 4:** Homogeneous single-cell fitting to heterogeneous population aggregates (`CV=0.25`) produces severe parameter bias (`104.7%`) hidden behind low residual loss (`0.39`).
- **Pre-existing repo guard note:** `tests/test_harness_guards.py::test_results_coverage_registered` fails on pre-existing unregistered `results/agsdr/*.json` files from prior commits (untouched here).

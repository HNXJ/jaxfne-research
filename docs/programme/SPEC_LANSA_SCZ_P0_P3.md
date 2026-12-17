# SPEC_LANSA_SCZ_P0_P3 — Prospective LANSA-SCZ Programme Specification

**Working Title:** *From Cortical Cytoarchitecture to Pathological Spectrolaminar Organization in Schizophrenia*  
**Status:** Prospective `SCZ-P0`–`SCZ-P2` analytical infrastructure ready; **data-blocked** on human-downloaded `media-2.xlsx` (Google reCAPTCHA gate on PMC). `SCZ-P3` recurrent GPU execution is held pending independent qualification of `SCZ-P0`–`SCZ-P2`.  
**Scope & Firewall:** Strictly separate from frozen LANSA manuscripts (`paper/jomission_lansa_v4_herrera/`, `paper/jomission_lansa_v5/`) and `manifests/sealed_artifacts.json`. Zero fitting to SCZ electrophysiological outcomes.

---

## 1. Primary Anatomical Source & Provenance Block
- **Source:** Mulvey et al. (2025 preprint), *Cell Density and mRNA Expression of Inhibitory Interneurons in Schizophrenia: A Meta-Analysis* (`PMC12154732`, `doi:10.1101/2025.05.23.655812`). Treated as quantitative research constraints rather than established clinical biomarkers.
- **Automated Fetch Block (Observed 2026-12-16):** Fetching `https://pmc.ncbi.nlm.nih.gov/articles/instance/12499156/bin/media-2.xlsx` returned a Google reCAPTCHA challenge page (`recaptcha/challengepage`). Automated CAPTCHA solving or bypass is prohibited.
- **Required Local Drop Path:** `data/external/mulvey2025/media-2.xlsx` (SHA-256 recorded at load time by `jomission.lansa_scz.load_mulvey_spreadsheet`). No synthetic Mulvey values may be substituted into scientific runs.

---

## 2. SCZ-P0 — Hierarchical Log-Response-Ratio Meta-Analysis
- **Prohibited Shortcut:** Do **not** convert Figure 3 $t'$-scores (`L2/L3/L4/L5`) directly into percentage reductions in neuronal density or synaptic conductance; $t'$-scores are standardized by measurement uncertainty.
- **Estimator:** From group-level healthy control (`HC`) and schizophrenia (`SCZ`) means, SDs/SEMs, and sample sizes in `media-2.xlsx`, compute study-level log response ratios:
  $$\delta_{\rho,c,l} = \log\!\left(\frac{\bar{\rho}_{\mathrm{SCZ},c,l}}{\bar{\rho}_{\mathrm{HC},c,l}}\right), \qquad \mathrm{Var}(\delta_{\rho,c,l}) \approx \frac{\mathrm{SD}_{\mathrm{SCZ}}^2}{n_{\mathrm{SCZ}}\bar{\rho}_{\mathrm{SCZ}}^2} + \frac{\mathrm{SD}_{\mathrm{HC}}^2}{n_{\mathrm{HC}}\bar{\rho}_{\mathrm{HC}}^2}.$$
- **Overlapping-Cohort Clustering & Random Effects:** Group records sharing `cohort_id` (or study/brain-bank sample) by inverse-variance-weighted cluster pooling prior to DerSimonian–Laird random-effects meta-analysis, yielding pooled $\hat{\delta}_{\rho,c,l}$, $\mathrm{SE}$, 95% CI, between-study heterogeneity $\tau^2$, $I^2$, and pathological density ratio $e^{\hat{\delta}_{\rho,c,l}}$.
- **Construct Separation:** Explicitly distinguish marker-positive cell density, actual neuronal loss, and gene-expression (`mRNA`) changes.

---

## 3. SCZ-P1 / SCZ-P2 — Analytical PFC Campbell & Observation Pipeline
- **Healthy Reference:** Chen et al. (2023) macaque PFC (`results/anatomy/macaque_population_tensor.json`, area `"PFC"`) mapped onto the 12-population (`S/M/D × E/PV/SST/VIP`) column (`N = 5,000`), serving as an initial cross-species approximation for human PFC (cross-species limitation explicitly retained).
- **Separated Density vs. Functional Impairment:**
  $$N_{c,l}^{\mathrm{SCZ}} = d_{c,l}\,N_{c,l}^{\mathrm{HC}}, \qquad g_{c,l}^{\mathrm{SCZ}} = s_{c,l}\,g_{c,l}^{\mathrm{HC}},$$
  where $d_{c,l} = e^{\hat{\delta}_{\rho,c,l}}$ scales population density at fixed tissue volume and $s_{c,l}$ is a hypothetical functional synaptic-strength scaling factor. **$s_{c,l}$ must never be equated directly with mRNA fold reduction** without independent physiological calibration.
- **Seven-Arm Factorial (`evaluate_pfc_scz_arms`):**
  1. `Healthy`: $d = 1, s = 1$.
  2. `SCZ-D`: empirical $d_{c,l}$, $s = 1$.
  3. `SCZ-F`: $d = 1$, parameterized $s_{c,l}$.
  4. `SCZ-DF`: empirical $d_{c,l}$ + parameterized $s_{c,l}$.
  5. `Spatial-Control`: same total inhibitory cell-count deficit as `SCZ-D`, redistributed uniformly across cortical layers (`S/M/D`), $s = 1$.
  6. `Rescue-D`: restore $d = 1$, retain $s_{c,l}$ (`SCZ-F` structural rescue).
  7. `Rescue-F`: retain $d_{c,l}$, restore $s = 1$ (`SCZ-D` functional rescue).
- **In-Degree Coupling Contrast:** Evaluate every arm under both `degree_mode="proportional"` ($k_{\mathrm{in}} \propto N_{\mathrm{pre}}$) and `degree_mode="compensated"` (homeostatic $k_{\mathrm{in}}$ preserved despite cell loss) to separate source-count effects from synaptic-connectivity loss.
- **Blind Outputs:** Predict both column-normalized and absolute depth–frequency maps, $\Delta P(z,f)$ residual maps relative to `Healthy`, $\mathrm{SSIM}_{100}$, $r_{\alpha\beta}$, $r_{\gamma 40}$, $M_{\mathrm{slope}}$, $z_{\mathrm{cross}}$, raw $\mathrm{DS}_{\alpha\beta}$ / $\mathrm{SD}_{\gamma 40}$, and hierarchical uncertainty intervals (`propagate_scz_uncertainty`).

---

## 4. Prospective Conditional SCZ-P3 — Recurrent JaxFNE Specification (HELD)
- **Trigger Gate:** Only after `SCZ-P0`–`SCZ-P2` receipts (`results/lansa_scz/lansa_scz_p0_p2_v1.json`) are generated from `data/external/mulvey2025/media-2.xlsx` and independently reviewed.
- **Design:** 3-seed (`1001, 1002, 1003`) 5,000-neuron AdEx PFC column (`JaxFNE v0.5.8`, finite LSA `O1_LSA_excl0.030`, rate-matched without spectral objectives) testing `Healthy`, `SCZ-D`, `SCZ-F`, `SCZ-DF`, `Spatial-Control`, `Rescue-D`, and `Rescue-F` on emergent collective covariance ($\lambda_m$, $\mathrm{PR} \le 12$, $M_1$), driven susceptibility $\hat{\chi}_{ml}(\omega)$, and perturbation growth $\hat{\lambda}_{\mathrm{RWS}}$.
- **Preregistered Falsifiable Hypothesis (Spontaneous Broadband vs. Stimulus-Induced Narrowband Gamma Dissociation):** Evaluate paired **spontaneous** (baseline unstimulated) vs. **stimulus-driven** (`S_E`/`M_E` input) extracellular power spectra, reporting $\Delta P_{\phi,\gamma}(\text{stim} - \text{base})$, gamma-band coherent cross-cell power fraction $f_{\mathrm{cross},\gamma}$, and driven susceptibility $\hat{\chi}_{S\leftarrow M/S}(\omega)$ across `Healthy`, `SCZ-D`, `SCZ-F`, `SCZ-DF`, and `Spatial-Control`. This tests whether superficial PV/SST deficits selectively dissociate spontaneous broadband gamma power from stimulus-induced narrowband gamma entrainment, **without assuming the sign or direction of recurrent effects** (both positive, null, and negative/disinhibitory outcomes will be preserved).

---

## 5. Healthy-Circuit Stimulus-Induced Gamma Investigation (`SCZ-H0`–`SCZ-H3`, Unblocked)

To establish the healthy mechanism before any pathological perturbation (`SCZ-P3`)—and independently of blocked `media-2.xlsx`—`SCZ-H0`–`SCZ-H3` test whether the qualified 5,000-neuron LANSA reference circuit (`JaxFNE v0.5.8`, `O1_LSA_excl0.030`, rate-matched without spectral loss) generates endogenous narrowband gamma under **nonoscillatory** physiological visual drive:

$$P_\phi(z,\omega\mid u) = P_{\mathrm{self}}(z,\omega\mid u) + P_{\mathrm{cross}}(z,\omega\mid u).$$

| Stage | Experiment | Dependency | Primary Observables & Controls |
| --- | --- | --- | --- |
| `SCZ-H0` | Spontaneous healthy LANSA baseline | None | Baseline $P_{\mathrm{self}}(z,\omega)$, $P_{\mathrm{cross}}(z,\omega)$, aperiodic $1/f^\chi$ fit, $\mathrm{SSIM}_{100}$ |
| `SCZ-H1` | Nonoscillatory physiological visual drive | None | Tonic DC step, inhomogeneous Poisson, or slow-envelope-modulated drive to `M_E`/`S_E`/`M_PV`; verify **absence of any imposed narrowband gamma peak** in input power spectra (acknowledging stochastic Poisson drive contains broadband gamma fluctuations) and include **matched-rate controls** |
| `SCZ-H2` | Emergent narrowband gamma test | `H1` | Aperiodic-subtracted narrowband $\gamma$ peak power ($\Delta\mathrm{dB}$), peak frequency $f_{\mathrm{peak}} \in [30, 90]\text{ Hz}$, FWHM bandwidth, `E–PV` phase lag, $\Delta P_{\mathrm{self}}$ vs.\ $\Delta P_{\mathrm{cross}}$, circular-shift / uncoupled replay controls |
| `SCZ-H3` | E–PV and E–SST circuit dissection | `H2` | Paired-seed perturbations of `S`/`M` `E->PV`, `PV->E`, and `SST->E` gain/kinetics separating broadband power shifts from narrowband covariance resonance |

**Strict Guards:** (1) Never inject gamma-band oscillatory drive to claim endogenous gamma; (2) never fit to protected empirical outcomes or modify frozen LANSA v4/v5 manuscripts or `manifests/sealed_artifacts.json`; (3) preserve null/negative outcomes if nonoscillatory drive fails to elicit a narrowband peak; (4) pathology-specific `SCZ-P3` remains held until `H3` + `SCZ-P0`–`SCZ-P2` (`media-2.xlsx`) are both complete.

### 5.1 Observed 3-Seed Exploratory GPU Results (`seeds = [1001, 1002, 1003]`, `JaxFNE 0.5.8`, `O1_LSA_excl0.030`)

Receipt: `results/lansa_scz/scz_h0_h3_healthy_gamma_v1.json` (`fig_scz_h0_h3_healthy_gamma.png`, runtime `1389.16 s`, `jax_backend = "gpu"`, `kirchhoff_err = 1.67e-16`). Paired 95% $t$-CIs use $\mathrm{df}=2$ ($t_{0.975,2}=4.30265$).

1. **`H0`–`H2` nonoscillatory drives (`H1` vs. `H0_Spontaneous`):**
   - Pure tonic visual drive (`H1_DC_Step`, zero gamma-band input power) increases `S_E` (`1.72 -> 2.58 Hz`), `S_PV` (`12.87 -> 16.70 Hz`), superficial `[30–90 Hz]` LFP power (`2.55e7 -> 3.20e7`, paired $\Delta = +6.51\times 10^6$ $[+5.16\times 10^6,\,+7.86\times 10^6]$, `+25.5%`), and `S_epv_gamma_coh` (`0.155 -> 0.226`, $\Delta = +0.071$ $[+0.006,\,+0.136]$), while reducing `sup_deep_gamma_ratio` (`0.754 -> 0.605`, $\Delta = -0.149$ $[-0.248,\,-0.050]$).
   - **Negative/qualification result on narrowband gamma:** Tonic step drive does **not** sharpen an endogenous narrowband gamma peak (`sup_gamma_peak_db` $5.96 \to 5.83\text{ dB}$, paired $\Delta = -0.13\text{ dB}$ $[-2.47,\,+2.21]$; FWHM $10.7 \to 14.0\text{ Hz}$). Over `93.5%` of superficial gamma power comes from coherent cross-cell covariances (`sup_f_cross_gamma = 0.936`), which collapse under per-cell circular-shift control (`circ = -0.019`).
2. **Shared vs. independent Poisson input control (`H1_Poisson_Shot` vs. `H1_Poisson_Shot_Indep`):**
   - Shared filtered Poisson drive inflates `S_epv_gamma_coh` relative to per-neuron independent Poisson trains (`0.393` vs. `0.213`, paired $\Delta = +0.180$ $[+0.115,\,+0.244]$) with noisy trends toward higher raw power ($\Delta = +7.08\times 10^6$ $[-2.81\times 10^6,\,+1.70\times 10^7]$) and `r_gm40` (`0.358` vs. `0.257`, $\Delta = +0.101$ $[-0.299,\,+0.501]$), demonstrating that part of shared-Poisson gamma enhancement reflects exogenous common-input synchrony rather than purely autonomous recurrence.
3. **`H3` superficial PV vs. SST perturbations (unmatched & homeostatically rate-matched):**
   - **Unmatched `-50% S_PV` (`H3_Red_S_PV_50`):** Reduces spontaneous superficial gamma power (`1.68e7` vs. `2.55e7`, $\Delta = -8.69\times 10^6$ $[-1.36\times 10^7,\,-3.81\times 10^6]$) and spontaneous `r_gm40` (`-0.114` vs. `+0.246`, $\Delta = -0.360$ $[-0.571,\,-0.150]$); stimulated `ssim_100` drops (`0.172` vs. `0.323`, $\Delta = -0.152$ $[-0.241,\,-0.063]$).
   - **Rate-matched `-50% S_PV` (`H3_Red_S_PV_50_RateMatched`):** Restoring superficial firing rates (`S_E` $1.69 / 2.69\text{ Hz}$) restores total stimulated gamma power (`2.96e7` vs. `3.20e7`, $\Delta = -2.38\times 10^6$ $[-1.24\times 10^7,\,+7.67\times 10^6]$) and **increases** `sup_deep_gamma_ratio` (`0.962` vs. `0.605`, $\Delta = +0.357$ $[+0.250,\,+0.465]$), **yet fails to restore spatial laminar gamma organization** (`r_gm40 = -0.011`, $\Delta = -0.319$ $[-0.625,\,-0.013]$; `ssim_100 = 0.180`, $\Delta = -0.143$ $[-0.258,\,-0.028]$; `S_epv_gamma_coh = 0.141`, $\Delta = -0.086$ $[-0.170,\,-0.001]$).
   - **Exact synaptic current attribution (`sup_gamma_components` in stimulated state):** In `H3_Healthy`, stimulated superficial `[30–90 Hz]` LFP comprises `PV = 3.32e7`, `SST_VIP = 1.67e7`, `AMPA_local = 2.89e6`, `AMPA_S2D = 3.02e4`, and destructive `cross_component = -2.09e7` (`sum = 3.20e7`). Under `H3_Red_S_PV_50_RateMatched`, `PV` drops to `9.56e6`, `SST_VIP` remains `1.66e7`, and `cross_component` flips sign to `+6.36e5`, pinning spatial degradation (`r_gm40 = -0.011`) to inhibitory current-source redistribution rather than mere scalar rate reduction.
   - **`-50% S_SST` (unmatched & rate-matched) and `PV tau 8ms` controls:** Under stimulation, `-50% S_SST` (`raw = 3.11e7`, `r_gm40 = 0.331`, `ssim = 0.325`), rate-matched `-50% S_SST` (`raw = 3.13e7`, `r_gm40 = 0.233`, `ssim = 0.302`), and `PV tau 8ms` (`raw = 3.15e7`, `r_gm40 = 0.303`, `ssim = 0.320`) all retain 95% paired CIs spanning zero relative to Healthy; `-50% Both` yields the largest combined drop (`raw = 1.91e7`, $\Delta = -1.30\times 10^7$ $[-1.94\times 10^7,\,-6.50\times 10^6]$; `r_gm40 = -0.135`, $\Delta = -0.442$ $[-0.696,\,-0.188]$).

Exploratory healthy-substrate results only (`SCZ-P0`–`SCZ-P2` remain data-blocked on human-downloaded `media-2.xlsx`, and pathology-specific `SCZ-P3` remains held).

### 5.2 Direct Paired Rate-Matched PV-vs.-SST Contrasts (`DERIVED` from `scz_h0_h3_healthy_gamma_v1.json`)

Receipt: `results/lansa_scz/scz_h3_pv_vs_sst_ratematched_contrasts_v1.json` (verified by `tests/test_scz_h3_pv_vs_sst_contrasts.py`; mechanical reconciliation against `scz_h0_h3_healthy_gamma_v1.json` passes with `max_mean_err = 0.00307`, `max_sem_err = 0.00233`, `n = 3`, `df = 2`, $t_{0.975,2} = 4.30265$).

1. **Residual rate mismatches (`H3_Red_S_PV_50_RateMatched` vs. `H3_Red_S_SST_50_RateMatched`):**
   - **Stimulated DC:** `S_E` `2.686` vs. `2.728 Hz` (`PV_RM - SST_RM = -0.042 Hz`, `-1.5%`, paired CI `[-0.090, +0.010]`); `M_E` `5.486` vs. `5.424 Hz` (`+0.062 Hz`, `+1.1%`); `D_E` `5.026` vs. `5.064 Hz` (`-0.038 Hz`, `-0.7%`); `S_SST` `4.454` vs. `4.303 Hz` (`+0.152 Hz`, `+3.5%`); **largest residual mismatch is `S_PV`**: `15.884` vs. `16.754 Hz` (`-0.870 Hz`, `-5.2%`, paired CI `[-1.092, -0.641]`).
   - **Spontaneous:** `S_E` `1.691` vs. `1.849 Hz` (`-0.158 Hz`, `-8.5%`); `S_PV` `13.124` vs. `12.631 Hz` (`+0.493 Hz`, `+3.9%`); `S_SST` `3.858` vs. `3.907 Hz` (`-0.050 Hz`, `-1.3%`); `D_E` `5.051` vs. `5.085 Hz` (`-0.034 Hz`, `-0.7%`).
2. **Direct `PV_RM - SST_RM` contrasts (`EXACT_PAIRED_PER_SEED` for logged metrics; `SUMMARY_BOUNDED` for `sup_gamma_raw` & `S_epv_gamma_coh`):**

| Metric (`PV_RM - SST_RM`) | State | Mean $\Delta$ | Paired SEM (or Welch / Tri. Bound) | 95% $t$-CI (`df=2`) | Cohen's $d_z$ | Evidence Class |
|---|---|---|---|---|---|---|
| `sup_deep_gamma_ratio` | StimDC | `+0.4077` | `0.0401` | `[+0.2353, +0.5801]` | `+5.87` | `EXACT_PAIRED_PER_SEED` |
| `r_gm40` | StimDC | `-0.2443` | `0.0170` | `[-0.3176, -0.1710]` | `-8.28` | `EXACT_PAIRED_PER_SEED` |
| `ssim_100` | StimDC | `-0.1223` | `0.0108` | `[-0.1688, -0.0758]` | `-6.54` | `EXACT_PAIRED_PER_SEED` |
| `sup_gamma_peak_db` | StimDC | `+3.983 dB` | `0.552 dB` | `[+1.608, +6.359 dB]` | `+4.17` | `EXACT_PAIRED_PER_SEED` (30 Hz edge) |
| `sup_f_cross_gamma` | StimDC | `+0.0133` | `0.0035` | `[-0.0018, +0.0285]` | `+2.18` | `EXACT_PAIRED_PER_SEED` (CI spans 0) |
| `sup_gamma_raw` | StimDC | `-1.66e6` (`-5.3%`) | Welch `1.81e6` / Tri. `3.65e6` | Welch `[-9.43e6, +6.11e6]` | — | `SUMMARY_BOUNDED` (CI spans 0) |
| `S_epv_gamma_coh` | StimDC | `-0.0884` | Welch `0.0116` / Tri. `0.0340` | Welch `[-0.1382, -0.0386]` / Tri. `[-0.2345, +0.0577]` | — | `SUMMARY_BOUNDED` |
| `r_gm40` | Spont | `-0.2823` | `0.0065` | `[-0.3103, -0.2544]` | `-25.12` | `EXACT_PAIRED_PER_SEED` |
| `ssim_100` | Spont | `-0.1063` | `0.0170` | `[-0.1796, -0.0331]` | `-3.61` | `EXACT_PAIRED_PER_SEED` |
| `sup_gamma_raw` | Spont | `-6.27e6` (`-28.9%`) | Welch `1.40e6` / Tri. `3.19e6` | Welch `[-1.23e7, -2.34e5]` / Tri. `[-2.00e7, +7.44e6]` | — | `SUMMARY_BOUNDED` |

3. **Non-equivalence qualification:** With `n = 3` seeds (`df = 2`), CIs spanning zero (e.g., `sup_gamma_raw` and `sup_f_cross_gamma` in StimDC) establish **no detected difference**, **not** statistical equivalence. Conversely, spatial-spectral divergence (`r_gm40`, `ssim_100`, `sup_deep_gamma_ratio`) separates rate-matched PV from rate-matched SST with large paired effect sizes ($|d_z| = 5.87\text{–}8.28$ in StimDC; $3.61\text{–}25.12$ in Spont).

### 5.3 Exploratory Closure (`SCZ-H3`, Owner Ruling 2026-12-17)

`SCZ-H3` is **closed as exploratory evidence of cell-type-dependent gamma spatial-spectral organization under approximate rate matching** (no additional SCZ simulations planned). All qualifications remain binding: residual `S_PV` rate mismatch (`-0.870 Hz`, `-5.2%`), unadjusted multiplicity across metrics, `n = 3` seed limitation, and explicit non-claim of an established schizophrenia mechanism.

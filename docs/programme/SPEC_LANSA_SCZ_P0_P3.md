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

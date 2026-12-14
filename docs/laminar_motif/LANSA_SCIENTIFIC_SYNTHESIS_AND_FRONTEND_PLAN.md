# LANSA Scientific Synthesis & Read-Only Frontend Blueprint

Canonical midend synthesis for the LANSA programme, integrating the biophysical forward-model findings, morphological transfer-function dispersion vs. cross-cell neuronal source coherence, endogenous covariance & EPH-1 ephaptic measurements, spectrum-blind emergence diagnosis, test-tier baseline classification, and the read-only editorial blueprint for any future manuscript beyond frozen `paper/jomission_lansa_v2_9/`.

---

## 1. Three-Object & Four-Question Architecture

To separate cortical neurobiology from internal lab chronology, all outward-facing LANSA synthesis is organized around **three physical signal objects** and **four scientific questions**:

| Object | Definition | Physical / Statistical Role |
|---|---|---|
| **1. Neuronal population activity** | Spiking rates & power spectra across L2/3 (`S`), L4 (`M`), L5/6 (`D`) | Circuit-level rhythm generation |
| **2. Local synaptic-current proxy** | Signed local transmembrane synaptic drive (`I_AMPA`, `I_GABA`) | Unprojected local drive; matches empirical SL motif in LFP space only as a non-physical proxy |
| **3. Conservation-closed extracellular LFP** | Kirchhoff-closed ($\sum I_m = 0$) 2-compartment / Rall-cable projection $\phi(z_k) = \sum K \cdot I_m - \phi_{\mathrm{ref}}$ | Physical extracellular observable measured by laminar probes |

**Four Scientific Questions:**
1. **Q1 (Reconstruction):** Can a biologically constrained cortical column reproduce the empirical spectrolaminar (SL) motif?
2. **Q2 (Emergence without spectral objectives):** Which components of laminar spectral organization emerge from physiological rate homeostasis and interneuron circuitry without oscillatory objectives?
3. **Q3 (Proxy-to-LFP biophysical divergence):** Why does a local synaptic proxy match empirical LFP profiles while Kirchhoff-closed physical forward LFP models diverge?
4. **Q4 (Geometry, covariance, and observability):** How do compartment targeting, macaque apical morphology, morphological transfer-function dispersion, neuronal source coherence, and electrode referencing jointly determine extracellular SL expression and inverse identifiability?

---

## 2. Consolidated Quantitative Findings (Observed)

### 2.1 Preceding-Sample FIR Reconstruction vs. Lagged Prediction (`spectral_decomp_and_fir_controls_v2_summary.json`)
- **Rates only (`base_syn_lfp`):** `cv_long_k0 = 0.2076`, `cv_long_k1 = 0.1954`.
- **Rates + synaptic currents (`rates_plus_syn`):** `cv_long_k0 = 0.9994` vs. `cv_long_k1 = 0.2054`.
- **Interpretation:** Near-perfect $R^2$ (`0.9994`) requires contemporaneous (`k=0`) synaptic currents that are themselves ingredients of the field generator; lagged prediction from preceding samples (`k=1`, >= 5 ms) collapses to `0.2054`. No causal identification is established by these regression fits.

### 2.2 Source-Geometry Factorial & Macaque Heterogeneity (`source_geometry_factorial_and_heterogeneity.json`)
Evaluated across $n=10$ `Stage2:Ref` archives (`parity_rung0_err = 1.110e-16`, `max_kirchhoff_err = 1.388e-16`, `max_cov_rel_closure_err = 5.259e-16`), applying a **common** 9-channel source covariance $S(f)$ across heterogeneous morphological transfer functions $K_m(z, f)$:

| Macaque Area | Coherent `r_ab` | Coherent `r_gm40` | Coherent `D/S` | Incoherent `r_ab` | Incoherent `r_gm40` | Incoherent `D/S` | Cov `diag` | Cov `diag+within` | Cov `full` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V1** | `0.4014 ± 0.0430` | `0.3638 ± 0.0513` | `1.378` | `0.1768 ± 0.0850` | `0.6958 ± 0.0405` | `0.886` | `0.2232` | `0.2207` | `0.4014` |
| **V4/IT** | `0.3461 ± 0.0245` | `0.4895 ± 0.0521` | `1.245` | `-0.3417 ± 0.0727` | `0.6004 ± 0.0347` | `0.750` | `-0.0108` | `0.0270` | `0.3461` |
| **dlPFC** | `0.6954 ± 0.0168` | `0.6309 ± 0.0362` | `2.555` | `-0.1789 ± 0.0857` | `0.6009 ± 0.0311` | `0.987` | `0.2683` | `0.4402` | `0.6954` |

### 2.3 Morphological Transfer-Function Dispersion Normalization (`coherent_incoherent_norm_check.json`)
Exact algebraic identity verified to machine precision (`parity_rung0_err = 1.110e-16`, `max_kirchhoff_err = 1.388e-16`, `max_disp_rel_closure_err = 9.657e-16`):
$$P_{\mathrm{inc}} = P_{\mathrm{coh}} + P_{\mathrm{disp}}, \qquad P_{\mathrm{disp}} = \frac{1}{M}\sum_{m=1}^{M} (K_m - \bar{K})\,S\,(K_m - \bar{K})^*$$

| Macaque Area | Layer Retention `coh/inc` (S / M / D) | `P_inc / P_coh` | `P_inc` `r_ab` | `P_inc` (layer-norm matched) `r_ab` | `P_disp` `r_ab` | `P_disp` `D/S` |
|---|---|---:|---:|---:|---:|---:|
| **V1** | `0.369 / 0.549 / 0.567` | `1.806` | `0.1768` | `0.3714` | `-0.2148` | `0.320` |
| **V4/IT** | `0.415 / 0.560 / 0.545` | `1.867` | `-0.3417` | `-0.1815` | `-0.6207` | `0.250` |
| **dlPFC** | `0.470 / 0.560 / 0.514` | `1.983` | `-0.1789` | `-0.0875` | `-0.8122` | `0.235` |

- **Scope & Distinction:** This experiment applies a *common* 9-channel source covariance $S(f)$ to different morphological transfer functions $K_m$; it isolates **morphological transfer-function dispersion** ($K_m - \bar{K}$) and does **not** independently estimate arbitrary cross-cell neuronal source covariance. The coherent-vs-incoherent gap is not a uniform `1/M` vs. `1/M^2` scaling artifact or a per-layer RMS norm mismatch (`r_ab` remains `-0.1815` in V4/IT and `-0.0875` in dlPFC after layer-norm matching) because $P_{\mathrm{disp}}$ is superficial-biased (`D/S = 0.235–0.320`, `r_ab = -0.215` to `-0.812`).

### 2.4 Parameterized Cross-Cell Normalized Cross-Covariance vs. Morphological Dispersion (`coherence_vs_dispersion_analysis.json`)
To separate morphological transfer-function dispersion from parameterized cross-cell normalized cross-covariance under shared $S(f)$ (`parity_rung0_err = 1.110e-16`, `max_kirchhoff_err = 1.388e-16`, `max_uniform_direct_rel_err = 1.692e-15`, `min_psd_eig = -1.110e-16`):
$$P(\rho, M_{\mathrm{eff}}) = \left(\rho + \frac{1-\rho}{M_{\mathrm{eff}}}\right) P_{\mathrm{coh}} + \frac{1-\rho}{M_{\mathrm{eff}}} P_{\mathrm{disp}}$$

| Macaque Area | `M_eff=500, rho=0` `r_ab` / `r_gm40` | `M_eff=500, rho=0.01` `r_ab` / `r_gm40` | Depth `lambda_c=0.10mm` `r_ab` / `r_gm40` | `deep_enhanced` `(0.005,0.005,0.10)` `r_ab` / `r_gm40` | `band_diff` `(ab=0.05, gm=0.005)` `r_ab` / `r_gm40` |
|---|---:|---:|---:|---:|---:|
| **V1** | `0.1768 / 0.6958` | `0.3843 / 0.4864` | `0.3899 / 0.4800` | `0.4400 / -0.1945` | `0.3986 / 0.5603` |
| **V4/IT** | `-0.3417 / 0.6004` | `0.2361 / 0.5850` | `0.1858 / 0.4947` | `0.2683 / -0.7816` | `0.3244 / 0.6191` |
| **dlPFC** | `-0.1789 / 0.6009` | `0.5937 / 0.6824` | `0.5551 / 0.6166` | `0.6598 / -0.5804` | `0.6762 / 0.6919` |

- **Terminology & Mechanistic Result:** Here $\rho$ is a **normalized cross-covariance coefficient** under shared $S(f)$, which is distinct from experimentally measured **magnitude-squared coherence** ($\mathrm{MSC}$, $|\gamma_{mn}(f)|^2$). At $M_{\mathrm{eff}} = 500$, `1%` uniform cross-cell normalized cross-covariance ($\rho = 0.01$) flips `r_ab` positive in V4/IT (`-0.3417 -> +0.2361`) and dlPFC (`-0.1789 -> +0.5937`). Band-differential $\rho$ (`rho_ab = 0.05`, `rho_gm = 0.005`) yields positive `r_ab` and `r_gm40` across all three areas, whereas `deep_enhanced` inverts `r_gm40` (`-0.1945` to `-0.7816`).

### 2.5 Endogenous Source Covariance, EPH-1 Ephaptic Coupling & Multi-Cell Forward LFP (`endogenous_source_covariance_v1.json`)
Measured directly from `M = 50` sampled excitatory neurons per layer (`S`, `M`, `D`) in GPU AdEx simulations (`3 seeds`, `parity_max_spike_diff = 0`, `max_eph_kirchhoff_err = 0.0`, `max_pop_sum_rel_err = 3.25e-15`, `max_endog_decomp_rel_err = 1.91e-16`):

| Arm | Total-Current `rho_ab` (`S / M / D`) | Total-Current `rho_gm40` (`S / M / D`) | `E_axis_rms` (`S / M / D`, mV/mm) | `P_endog` `r_ab / r_gm40` (V1) | `P_endog` `r_ab / r_gm40` (V4/IT) | `P_endog` `r_ab / r_gm40` (dlPFC) |
|---|---|---|---|---:|---:|---:|
| **`B0_baseline`** | `0.0285 / 0.0063 / 0.0067` | `0.0306 / 0.0046 / 0.0018` | `0 / 0 / 0` | `-0.6990 / 0.4994` | `-0.6609 / 0.6790` | `-0.6412 / 0.8068` |
| **`CTRL_shared5pct`** | `0.0515 / 0.0368 / 0.0469` | `0.0694 / 0.0535 / 0.0529` | `0 / 0 / 0` | — | — | — |
| **`I1_recurrent`** | `0.0268 / 0.0118 / 0.0252` | `0.0112 / 0.0025 / 0.0032` | `0 / 0 / 0` | `0.4206 / 0.0104` | `0.3336 / 0.2376` | `0.2599 / 0.4834` |
| **`EPH_I1_alpha1`** | `0.0286 / 0.0116 / 0.0278` | `0.0122 / 0.0042 / 0.0043` | `0.0067 / 0.0101 / 0.0475` | — | — | — |
| **`EPH_I1_alpha20`** | `0.0317 / 0.0115 / 0.0282` | `0.0113 / 0.0024 / 0.0025` | `0.0067 / 0.0101 / 0.0475` | `0.4449 / 0.0608` | `0.3597 / 0.2831` | `0.3212 / 0.5294` |

- **Null Control & MSC vs. $\hat{\rho}_{\mathrm{endog}}$:** Window-permutation null floors are `~0.0556` (`1/18`) for $\widehat{\mathrm{MSC}}$ vs. `~0.000–0.016` for $\hat{\rho}_{\mathrm{endog}}$.
- **Mechanistic Interpretation:**
  1. `CTRL_shared5pct` confirms sensitivity: 5% shared external Poisson drive raises total-current $\hat{\rho}_{\mathrm{endog}}$ across all layers and bands.
  2. Strengthening synaptic recurrence (`I1_recurrent` vs. `B0_baseline`) raises deep alpha/beta endogenous covariance (`D` `rho_ab`: `0.0067 -> 0.0252`), turning exact multi-cell forward LFP `r_ab` positive across all three macaque areas (`0.260–0.421`, with `48.2–49.9%` of alpha/beta LFP power from cross-cell terms), while gamma endogenous covariance remains weak (`0.0025–0.0112`, `cross_power_frac_gm40 = 6.0–6.6%`).
  3. EPH-1 ephaptic feedback (`alpha=1` and `alpha=20`) generates small extracellular fields (`0.0067–0.0475 mV/mm`) and only modest incremental shifts in $\hat{\rho}_{\mathrm{endog}}$ and forward LFP `r_ab`/`r_gm40` relative to synaptic recurrence `I1`.

### 2.6 Recurrence Continuation, 4-Component Dissection & Frozen-Reference Ephaptic Sweep (`recurrence_and_ephaptic_dissection_v1.json`)
Paired-seed (`1, 2, 3`) GPU mechanistic dissection (`parity_max_spike_diff = 0`, `replay_self_max_spike_diff = 0`, `max_eph_kirchhoff_err = 0.0`, `max_comp_decomp_rel_err = 1.02e-15`, `max_endog_decomp_rel_err = 1.91e-16`):

- **4-Component Auto/Cross Decomposition (`R4`, layer `D`):**
  - **Alpha/beta (`10–30 Hz`, `cross_frac = 0.5436 ± 0.0913`):** Driven by **`AMPA_rec`** (`comp_rho = 0.0457 ± 0.0096`), **`GABA_SST`** (`0.0464 ± 0.0080`), and **`GABA_PV`** (`0.0403 ± 0.0016`), partially offset by negative E–I cross-terms, while **`AMPA_ext`** remains an uncorrelated null (`0.0034 ± 0.0017`).
  - **Gamma (`40–100 Hz`, `cross_frac = 0.1355 ± 0.0461`):** **`AMPA_rec`** (`0.0035 ± 0.0016`) and **`AMPA_ext`** (`0.0013 ± 0.0010`) remain near zero, while inhibitory **`GABA_PV`** (`0.0312 ± 0.0034`) and **`GABA_SST`** (`0.0159 ± 0.0033`) carry modest gamma covariance.
- **Recurrence Continuation (`R0..R4`, V1 template):**

| Level | `g_rec_E/g_ext` (`S / M / D`) | `P_endog` `r_ab` (mean ± SD) | `P_endog` `r_gm40` (mean ± SD) |
|---|---|---:|---:|
| **`R0`** | `0.0044 / 0.0107 / 0.0132` | `-0.6990 ± 0.0533` | `+0.4994 ± 0.0127` |
| **`R1`** | `0.0169 / 0.0379 / 0.0511` | `-0.5570 ± 0.0454` | `+0.3587 ± 0.0743` |
| **`R2`** | `0.0767 / 0.1337 / 0.1591` | `+0.2755 ± 0.0970` | `+0.0253 ± 0.0217` |
| **`R3`** | `0.1451 / 0.2121 / 0.2306` | `+0.4134 ± 0.0477` | `+0.0464 ± 0.0399` |
| **`R4`** | `0.2211 / 0.3033 / 0.3117` | `+0.4206 ± 0.0334` | `+0.0104 ± 0.0279` |

  Alpha/beta emergence and gamma deterioration occur together between `R1` and `R2`.

- **Frozen-Reference Acute Ephaptic Sweep (`alpha = 0..1.0` on `R4`) & Replay Controls:**
  - Passive endogenous field at `alpha = 0` is already `0.006055 / 0.009616 / 0.046138 mV/mm` (`S/M/D`), shifting by only `-2.28e-5 / -3.74e-6 / +4.19e-5 mV/mm` at `alpha = 1.0` (`0.006032 / 0.009613 / 0.046180 mV/mm`) — explaining why 4-decimal field RMS appeared nearly invariant across gains.
  - At `alpha = 1.0`: `dV_eph_rms = 0.724 / 1.154 / 5.542 uV`, `I_eph_rms = 0.0072 / 0.0115 / 0.0554 pA` (`0.0033% / 0.0042% / 0.0182%` of `I_syn_rms`). Paired deltas vs. `alpha = 0` show spike-timing shifts (`58,783 ± 614` diffs) but no consistent shift in `D` `rho_ab` (`+0.0026 ± 0.0087`) or V1 `r_ab` (`+0.0105 ± 0.0193`).
  - Open-loop `replay_cross_seed_open_loop` (`Delta r_ab` V1 `+0.0170 ± 0.0257`) and `replay_time_reversed_open_loop` (`-0.0164 ± 0.0215`) produce comparable seed-variable deltas within 1 SD of zero.

### 2.7 Layer-Specific Recurrence, Signed 4-Component LFP Power, Generic-Noise Control & Adaptive HDP-with-EPH (`layer_recurrence_and_ephaptic_controls_v1.json`)
Paired-seed (`1, 2, 3`) GPU mechanistic package (`max_eph_kirchhoff_err = 0.0`, `max_pop_sum_rel_err = 5.56e-15`, `max_endog_decomp_rel_err = 1.92e-16`, `max_signed_lfp_closure_err = 6.05e-16`):

- **Physiological Scale & Macrocolumn Attenuation:** `Delta_V_eph [mV] = alpha * K_eph [mm] * E_axis [mV/mm]` (`K_eph_E = 0.12 mm = 0.12 mV/(V/m)`), `I_eph [pA] = g_L [nS] * Delta_V_eph [mV]`. Because finite-disc geometry at `N = 1,200` (`R_D = 42.3 um`) yields `0.001224 mV/mm/pA` vs. `0.019878 mV/mm/pA` at `N = 50,000` (`R_D = 272.8 um`), `alpha = 1` in the `N = 1,200` column is `6.16%` (`0.0616x`) of a macrocolumn, whereas `alpha = 10` probes macrocolumn-scale fields (`~0.46 mV/mm`).
- **Layer-Specific Recurrence Dissection (`L0..L5`, V1 template & separated observables):**

| Arm | `V1` `r_ab` (mean ± SD) | `V1` `r_gm40` (mean ± SD) | `lfp_ab D/S` | `lfp_gm40 S/D` | `S` `gm40` excess (dB) |
|---|---:|---:|---:|---:|---:|
| **`L0_baseline`** | `-0.7432 ± 0.0402` | `+0.5574 ± 0.0081` | `0.280` | `2.023` | `2.85` |
| **`L1_S_only`** | `+0.0064 ± 0.1304` | `+0.1363 ± 0.0129` | `0.797` | `0.920` | `1.85` |
| **`L2_M_only`** | `-0.7338 ± 0.0174` | `+0.6408 ± 0.0229` | `0.214` | `2.330` | `2.54` |
| **`L3_D_only`** | `-0.3015 ± 0.0994` | `+0.3038 ± 0.0266` | `0.612` | `0.903` | `3.01` |
| **`L4_interlaminar_only`** | `-0.5499 ± 0.1465` | `+0.3386 ± 0.1161` | `0.566` | `1.072` | `3.13` |
| **`L5_global_R4`** | `+0.4352 ± 0.1099` | `-0.0006 ± 0.0924` | `1.847` | `0.654` | — |

  Neither any single-layer boost nor interlaminar-only recurrence recovers both motifs; `L1_S_only` degrades superficial gamma excess (`2.85 -> 1.85 dB`), and `L3_D_only` fails to reach `D/S > 1` (`0.612`).
- **Signed 4-Component Extracellular LFP Power Budget (`L5_global_R4`, V1):**
  - At `D` (`z = +0.30 mm`, `10–30 Hz`): `P_LFP = 1265.2` = `within_cell_same_comp` (`+779.5`, `61.9%`) + `within_cell_cross_comp` (`-45.7`, `-3.5%` within-neuron cancellation) + `within_pop_coherence` (`+390.4`, `+30.3%`) + `cross_pop_coherence` (`+141.0`, `+11.4%`).
  - At `S` (`z = -0.40 mm`, `10–30 Hz`): `P_LFP = 694.9` = `+632.0` (`91.5%`) `- 14.7` (`-2.2%`) `+ 751.1` (`+107.4%`) **`- 673.4` (`-96.7%` negative cross-population cancellation)**.
  - In gamma (`40–100 Hz`), single-cell auto-power (`within_cell_same_comp`) dominates (`91.3%` at `S` and `91.3%` at `D`).
- **Normalized Spike Divergence vs. Generic Weak Noise & Open-Loop Audit (`L5_global_R4`):**
  - `closed_loop_alpha_1p0` (`norm_spike_diff_frac = 1.9998 ± 0.0092` of `27,278 ± 408` ref spikes) is matched by `CTRL_generic_weak_noise` (`1.9970 ± 0.0030`, `Delta r_ab = -0.0393 ± 0.0857`), showing that the raw spike-step differences reflect generic chaotic trajectory sensitivity.
  - Open-loop `q` matching verified: `replay_cross_seed` (`q_rms_ratio = 1.0001`, `q_psd_corr = 0.9649`, `q_cov_12x12_corr = 0.9957`); `replay_time_reversed` (`1.0201`, `0.9863`, `0.9534`).
- **Adaptive HDP-with-EPH (`alpha_train = 0, 1, 10`):** Weight divergence is `~29.4%` (`0.2941 ± 0.0044` at `a1`, `0.2936 ± 0.0062` at `a10`) while rate homeostasis holds (`mean_abs_log_rate_err = 0.1307` at `a1`, `0.1035` at `a10`). Acute removal from `trained_a10` (`test_a0_removed`) yields paired `Delta r_ab = -0.0184 ± 0.0750` and `Delta rho_ab(D) = +0.0056 ± 0.0090` (paired SD across `n=3` seeds; no equivalence or significance claimed).

### 2.8 Cross-Spectral Pair Decomposition, Targeted Combinations, Macrocolumn Scaling & Matched-Noise HDP (`cross_spectral_and_scaling_dissection_v1.json`)
Paired-seed (`1, 2, 3`) GPU mechanistic package (`max_eph_kirchhoff_err = 0.0`, `max_pop_sum_rel_err = 5.56e-15`, `max_endog_decomp_rel_err = 2.13e-16`, `max_signed_lfp_closure_err = 6.05e-16`, `max_pair_closure_err = 1.07e-15`, `max_coh_disp_closure_err = 1.79e-18`):

- **Population-Pair Cross-Spectral Decomposition & Counterfactual Ablations (`L5_global_R4`, V1):**
  - At `S` (`z = -0.40 mm`, `10–30 Hz`, `P_LFP = 694.9`), superficial suppression is driven by `two_S_D = -637.0` and `two_S_M = -106.9` against `S_S = 711.6`, `D_D = 645.0`. Top off-diagonal pairs: `S_GABA_SST__D_AMPA_rec` (`-376.1`; `same_projection_antiphase_current`: `cos_psi = +0.994`, `cos_phi_I = -0.796`, conductance-aligned `cos_phi_G = +0.796`), `S_AMPA_rec__D_AMPA_rec` (`-180.0`; `opposite_projection_inphase_current`: `cos_psi = -0.993`, `cos_phi_I = +0.968`), and `S_GABA_SST__D_GABA_SST` (`-141.9`; `opposite_projection_inphase_current`: `cos_psi = -0.996`, `cos_phi_I = +0.995`).
  - Zeroing cross-layer terms (`P_diag_layers_only`) drops `r_ab` (`+0.4352 -> +0.2576`) and flips `lfp_ab D/S` below 1 (`1.847 -> 0.838`); zeroing only `S-D` cross-layer terms (`P_no_S_D_cross`) similarly drops `lfp_ab D/S` (`1.847 -> 0.902`), whereas `P_no_D_layer` collapses `r_ab` (`-0.8292`, `ds_ab = 0.047`).
- **Targeted Spectrum-Blind Recurrence Combinations (`C1..C6`, V1):**
  - `C1_M_plus_D` (`r_ab = -0.4559 ± 0.1390`, `r_gm40 = +0.4981 ± 0.0800`), `C2_M_plus_D_plus_inter` (`-0.2227 ± 0.2357`, `+0.2326 ± 0.0806`), `C3_D_plus_inter` (`-0.0630 ± 0.0745`, `+0.1316 ± 0.0562`), `C4_S_plus_D_plus_inter` (`+0.2791 ± 0.0240`, `+0.0524 ± 0.0432`, `ds_ab = 1.328`), `C5_D_slow_SST_plus_S_fast_PV` (`-0.1149 ± 0.1580`, `+0.2280 ± 0.0367`), `C6_M_all_plus_D_E_SST_feedback` (`-0.3264 ± 0.1784`, `+0.3048 ± 0.0262`). None simultaneously recovers strong `r_ab` and `r_gm40`.
- **Actual Macrocolumn Scaling (`N = 2400..4800`) vs. Amplified Small Column (`N = 1200`):**
  - Geometric ratios `alpha_equiv_geom = 1.909, 2.741, 3.506` (`N = 2400, 3600, 4800`). Under `fixed_K`, realized `E_axis_rms(D)` scales nearly linearly (`1.882x, 2.673x, 3.398x` vs. `N=1200` `0.04509 -> 0.15323 mV/mm` at `N=4800`), exceeding incoherent `1/sqrt(N)` predictions (`1.350x, 1.583x, 1.753x`) because of endogenous coherence. Under `fixed_p`, `E_rms` scales `1.646x` (`N=2400`) and `2.348x` (`N=3600`). Acute `alpha=1` at `N=4800` yields `Delta r_ab = +0.0145 ± 0.0828`, `Delta rho_D = +0.0007 ± 0.0089`.
- **Matched-Noise Adaptive HDP Control & Observable Hierarchy (`N = 1200`, `L5_global_R4`):**
  - Edge-level weight divergence vs. `HDP_a0` is `0.2941` (`HDP_a1`), `0.2936` (`HDP_a10`), `0.2935` (`HDP_ctrl_noise_a1`), and `0.3001` (`HDP_ctrl_noise_a10`), while block-mean weight divergence is `0.0439–0.0533` (`block_mean_corr = 0.9956–0.9967`), proving the `~29.4%` edge divergence reflects generic trajectory sensitivity rather than ephaptic-specific restructuring. Across `isi_cv(D)` (`0.582–0.603`), `rho_ab(D)` (`0.0179–0.0198`), `r_ab` (`0.2939–0.4352`), and acute removal deltas (`Delta r_ab = -0.0184 ± 0.0750` for `HDP_a10` vs. `+0.0587 ± 0.0501` for `HDP_ctrl_noise_a10`), ephaptic and matched-noise training arms remain indistinguishable at `n = 3`.

### 2.9 Inverse PSD Source-Covariance Reconstruction & Slow-NMDA Dissection (`inverse_cov_and_slow_nmda_dissection_v1.json`)
Paired-seed (`1, 2, 3`) analytical + GPU mechanistic package (`max_eph_kirchhoff_err = 0.0`, `max_pop_sum_rel_err = 3.42e-15`, `max_endog_decomp_rel_err = 2.18e-16`, `max_signed_lfp_closure_err = 5.63e-16`, `max_pair_closure_err = 1.07e-15`, `max_coh_disp_closure_err = 1.79e-18`, `max_nmda_charge_err = 3.38e-11`):

- **Analytical PSD-Constrained $9\times 9$ Inverse Source-Covariance Reconstruction:**
  - `diagonal` ($\gamma_{\max} = 0$) reaches only `r_ab = 0.7738 / 0.6887 / 0.7299` (`V1 / V4 / dlPFC`) and requires unphysical source power ratios (`src_D/S(ab) = 3,756x / 22,352x / 32,097x`).
  - With modest cross-population coherency (`full_cross_g0p3`, $\gamma_{\max} = 0.30$), `V1` achieves `r_ab = 0.9393`, `r_gm40 = 0.8103` (`ds_ab = 3.190`, `sd_gm40 = 2.488`) at `src_D/S(ab) = 5.54x`; `V4` achieves `0.9078 / 0.9151`; `dlPFC` achieves `0.9062 / 0.9700`. `within_layer` ($\gamma_{\max} = 0.80$) achieves `0.9618 / 0.9687` (`V1`), `0.9330 / 0.9914` (`V4`), `0.9331 / 0.9960` (`dlPFC`), and `freq_invariant` ($S_{\mathrm{ab}} = S_{\mathrm{gm40}}$) still reaches `0.8854 / 0.8540` (`V1`).
- **Falsifiable 5-Arm Slow-NMDA (50 ms, Charge-Matched) vs. Fast-AMPA (2 ms) GPU Spiking Experiment:**
  - `N0_L0_AMPA_baseline` (`r_ab = -0.7432 ± 0.0402`, `r_gm40 = +0.5574 ± 0.0081`, `cos_ab = 0.1615`), `N1_L5_AMPA_only` (`+0.4352 ± 0.1099`, `-0.0006 ± 0.0924`, `cos_ab = 0.3768`), `N2_D_FB_NMDA50_M_fast` (`-0.5827 ± 0.0419`, `+0.5044 ± 0.0617`, `cos_ab = 0.2035`), `N3_L5_D_FB_NMDA50` (`+0.2694 ± 0.1050`, `+0.0786 ± 0.0265`, `cos_ab = 0.3241`), `N4_NEG_CTRL_S_NMDA50_D_AMPA` (`+0.4774 ± 0.0123`, `-0.0079 ± 0.0373`, `cos_ab = 0.4318`).
  - Replacing 80% of `D` and `D->S/M` AMPA with charge-matched 50 ms NMDA does **not** rescue joint `(r_ab, r_gm40)` and reduces both `r_ab` (`+0.4352 -> +0.2694`) and `cos_sim_vs_S_star_ab` (`0.3768 -> 0.3241`) relative to `N1_L5_AMPA_only`, falsifying the hypothesis that 50 ms NMDA in `D` + `D->S/M` alone unlocks $S^*$.

### 2.10 Feasible Source-Covariance Family & Dale/Allen Linearized Circuit Realizability (`feasible_cov_and_linear_circuit_v1.json`)
- **Feasible Covariance Family (`gamma_cap = 0.30`):**
  - A rank-1 correlation structure (`rank_1`) in `V1` already achieves `r_ab = 0.9416`, `r_gm40 = 0.9428` (`ds_ab = 2.999`, `sd_gm40 = 13.651`, `effective_rank = 1.66 / 1.46`).
  - Across an 8-seed regularized `V1` ensemble (`r_ab = 0.9336 ± 0.0136`, `r_gm40 = 0.8522 ± 0.0892`), leave-one-pair-out ablation identifies only **2 necessary pairs** (`drop >= 0.03`): `D_AMPA__D_PV` (`+0.1067`, phase consistency `0.997`) and `M_SST__D_PV` (`+0.0458`, `0.970`). Restricting to `k = 2` off-diagonal pairs (`k_2`) already reaches `(r_ab, r_gm40) = (0.9305, 0.9225)` vs. `(0.7738, 0.8707)` at `k = 0`.
  - A single shared cross-area template simultaneously achieves `(0.9378, 0.9067)` in `V1`, `(0.8905, 0.9324)` in `V4`, and `(0.8944, 0.9510)` in `dlPFC`.
- **Dale/Allen-Constrained Linearized Stochastic Circuits ($\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \boldsymbol{\xi}$, Uncorrelated Diagonal $\mathbf{Q}$):**
  - `M0_full_dale_allen` (`hurwitz_stable = true`, `max_real_eig = -5.038 s^-1`, `dale_sign_violations = 0`, `mask_violations = 0`, `min_eig_S_I >= 0`, `osc_hz = [19.38 Hz]`) achieves `V1` **`r_ab = 0.9633`, `r_gm40 = 0.8206`** (`ds_ab = 7.504`, `sd_gm40 = 5.323`, `src_D_over_S(ab) = 2.18x`) and generalizes out-of-sample to `V4` `(0.8061, 0.7314)` and `dlPFC` `(0.6978, 0.7301)`. Strongest pathways: `S_E->D_PV (+1115.0)`, `S_E->D_E (+201.7)`, `M_E->S_E (+103.0)`, `D_E->S_E (+102.2)`, `S_SST->D_PV (-42.2)`.
  - Ablations: `M1_no_interlaminar` (`V1` `0.9393 / 0.8188`, `V4` `0.7167 / 0.7201`, `src_D/S = 5.14x`), `M2_no_SST` (`V1` `0.9593 / 0.8155`, `src_D/S = 12.40x`), `M3_uniform_timescales` (`V1` `0.9455 / 0.8600`).

### 2.11 Realizability Audits & Spectrum-Blind Spiking Transfer (`realizability_audit_and_spiking_transfer_v1.json`)
- **PSD Preservation & Hard-Exclusion Necessity:**
  - All top-$K$ coherent pair truncations (`top_1`, `top_2`, `top_4`, `top_8`; `top_4` reaches `r_ab = 0.8978`, `r_gm40 = 0.8720`) and single/joint pair removals of `(6, 7)` (`D_AMPA__D_PV`) and `(5, 7)` (`M_SST__D_PV`) preserve positive semidefiniteness before projection (`is_psd_before_proj = true`). Removing `D_AMPA__D_PV` from the fitted rank-3 matrix reduces `r_ab` by `-0.0932` (`0.9498 -> 0.8566`), and removing both reduces `r_ab` by `-0.1393` (`0.8105`).
  - However, **hard-exclusion reoptimization** (`max_excluded_abs_entry = 0.0`, `min_eig >= 0.42`) still achieves `r_ab = 0.9050`, `r_gm40 = 0.9352` (`r_sum = 1.8403`) by recruiting alternative cross-layer pairs (`D_PV__D_SST`, `M_PV__D_PV`, `S_E__D_E`, `S_SST__D_PV`), demonstrating that `(6, 7)` and `(5, 7)` belong to a **sufficient equivalence class** rather than being uniquely necessary.
- **Dimensionless Physiological Gain Bounds ($G_{ij} = \tau_i W_{ij} \le G_{\max}$), Nonnormality, Ablations & LOAO Holdout:**
  - Under strict physiological gain bounds, `G_max = 0.5` (`max_W = 100.0 s^-1`, `spectral_abscissa = -29.08 s^-1`) achieves `V1` `r_ab = 0.9601`, `r_gm40 = 0.8083` (`ds_ab = 6.77`, `sd_gm40 = 5.17`), and `G_max = 1.0` achieves `0.9468 / 0.7986`. Every tested `G_max in {0.5, 1.0, 2.0, 4.0}` exhibits positive numerical abscissa ($\omega(\mathbf{A}) = +48.13$ to $+305.19\text{ s}^{-1}$, $\kappa(\mathbf{V}) = 4.86\text{–}24.55$), indicating nonnormal transient amplification despite Hurwitz stability.
  - Separating **acute fixed-parameter ablations** from **independently reoptimized ablations** at `G_max = 2.0`: acute `no_interlaminar` collapses `r_ab` (`0.4226 -> -0.1624`, `ds_ab = 0.408`), whereas independent reoptimization recovers `r_ab = 0.9226`, `r_gm40 = 0.8094` (`reopt_M1_no_interlaminar`), `0.8238 / 0.6317` (`reopt_M2_no_SST`), and `0.8393 / 0.5064` (`reopt_M3_uniform_timescales`).
  - **3-fold Leave-One-Area-Out (LOAO) holdout** at `G_max = 2.0`: `holdout_V1_macaque` (`r_ab = 0.7117`, `r_gm40 = 0.1914`, `ds_ab = 5.21`, `peak_ab = 10 Hz`, `peak_gm40 = 40 Hz`), `holdout_dlPFC_macaque` (`0.8351 / 0.5174`, `ds_ab = 2.71`, `sd_gm40 = 12.43`, `peak_ab = 20 Hz`), and `holdout_V4_IT_macaque` (`0.2324 / 0.3760`, `ds_ab = 0.43`, `peak_ab = 13 Hz`).
- **Spectrum-Blind GPU AdEx Spiking Transfer (`N = 1200`, `n = 3` seeds):**
  - `S0_baseline_L0`: `V1` `r_ab = +0.331 ± 0.094`, `r_gm40 = +0.013 ± 0.021`, `log_rate_err = 0.310`.
  - `S1_L5_global_R4`: `r_ab = -0.405 ± 0.175`, `r_gm40 = +0.027 ± 0.157`, `log_rate_err = 0.866`.
  - `S2_M0_pathway_transfer`: `r_ab = +0.221 ± 0.075`, `r_gm40 = +0.160 ± 0.135`, `log_rate_err = 0.315`.
  - `S3_M0_pathway_plus_M_local`: `r_ab = +0.290 ± 0.070`, `r_gm40 = +0.217 ± 0.058`, `log_rate_err = 0.391`.
  - Pathway-targeted transfer preserves physiological firing rates and improves `r_gm40` (`0.013 -> 0.217`) relative to `S0`, while realized `(6, 7)` and `(5, 7)` coherencies remain low (`0.052–0.145`), establishing that linear gain-bounded pathway scaling alone does not yet induce the full SL motif in nonlinear AdEx spiking networks.

### 2.12 AdEx Transfer Gap, Transient Amplification & Cross-Area LOAO Residuals (`adex_transfer_and_area_residuals_v1.json`)
- **Actual Transient Amplification & Resolvent Gain ($G_{\max} \in \{0.5, 1.0, 2.0, 4.0\}$):**
  - Although all tested `G_max` have positive numerical abscissa ($\omega(\mathbf{A}) > 0$), exact matrix-exponential amplification $M_{\mathrm{peak}} = \max_t \|e^{\mathbf{A}t}\|_2$ and $\mathcal{H}_2$ amplification remain modest at physiological gains (`G_max = 0.5`: $M_{\mathrm{peak}} = 1.239$ at $8.3\text{ ms}$, $K_{\mathrm{LB}} = 1.095$, $\mathcal{H}_2 = 1.466\times$; `G_max = 1.0`: $M_{\mathrm{peak}} = 1.560$ at $6.9\text{ ms}$, $\mathcal{H}_2 = 1.776\times$; `G_max = 2.0`: $M_{\mathrm{peak}} = 1.867$ at $15.5\text{ ms}$, $\mathcal{H}_2 = 2.109\times$), rising sharply only at `G_max = 4.0` ($M_{\mathrm{peak}} = 5.129$ at $22.2\text{ ms}$, $K_{\mathrm{LB}} = 2.521$, $\mathcal{H}_2 = 7.256\times$).
- **Why Linear Circuit Covariance Does Not Transfer to AdEx:**
  - *Population susceptibilities:* Open-loop AdEx `PV` neurons exhibit gamma-band gain (`228.8` in $\alpha/\beta$ $\to$ `310.5 Hz/nA` in $\gamma$, $f_{3\mathrm{dB}} = 64.5\text{ Hz}$ vs.\ linear `31.8 Hz`), whereas `E` cells roll off steeply (`108.1` $\to$ `31.6 Hz/nA`, $f_{3\mathrm{dB}} = 19.5\text{ Hz}$) with adaptation-induced phase lead (`+0.92` to `+1.30 rad`), and `SST` cells show `136.6` $\to$ `75.9 Hz/nA` ($f_{3\mathrm{dB}} = 17.6\text{ Hz}$).
  - *Effective loop gain & eigenmode mismatch:* `S0` effective spectral radius at `20 Hz` is `0.463` (vs.\ `0.609` at `G_max=0.5`, `1.297` at `G_max=2.0`). More critically, linear $\mathbf{S}_I^{\mathrm{lin}}$ is low-rank (top-1 eigenmode carries `73.1%` of $\alpha/\beta$ and `92.6%` of $\gamma$ variance), whereas closed-loop AdEx $\mathbf{S}_I^{\mathrm{AdEx}}$ is diffuse (`effective_rank = 5.62` in $\alpha/\beta$, `4.89` in $\gamma$; top-1 mode carries `28.0%–29.9%`; top-1 overlap $|\langle u_1^{\mathrm{AdEx}}, u_1^{\mathrm{lin}}\rangle|^2 = 0.456$ in $\alpha/\beta$ and `0.289` in $\gamma$).
- **Cross-Area LOAO Residual Attribution:**
  - Morphological forward-operator divergence $\|K_{\mathrm{area}} - K_{\mathrm{V1}}\|_F / \|K_{\mathrm{V1}}\|_F$ is `0.416` (`V4_IT`) and `0.680` (`dlPFC`) in $\alpha/\beta$ (Chen 2023 9-population JS divergence: `0.0061` and `0.0107` bits). Applying Chen 2023 density reweighting to the `V1` circuit leaves `V4` essentially unchanged (`r_ab = 0.3106 -> 0.3054`), whereas area-specific reoptimization of `M0` on `K_area` recovers `(0.9513, 0.8342)` in `V4_IT` and `(0.9167, 0.9407)` in `dlPFC`, isolating the preserved LOAO `holdout_V4_IT_macaque` failure (`r_ab = 0.2324, r_gm40 = 0.3760`) to fixed-weight mismatch across area-specific dipole morphology.

### 2.13 Complex Effective Interactions $\mathbf{L}(\omega)$, Biophysical Collective Modes & Controlled Cross-Area Swaps (`complex_L_collective_modes_and_swaps_v1.json`)
- **Complex $\mathbf{L}(\omega)$ Stability Margin, Resolvent Gain & Spectrum-Blind Biophysical Sweep (`C0..C5`, `n = 2` seeds):**
  - Across `C0_baseline` $\to$ `C3_balanced_high_rec` $\to$ `C4_high_rec_no_adapt`, the full frequency-domain Nyquist margin $\min_\omega \sigma_{\min}(\mathbf{I} - \mathbf{L}(\omega))$ narrows (`0.435 -> 0.151 -> 0.106`), peak $\alpha/\beta$ resolvent gain rises (`1.657 -> 2.156 -> 2.248`), and AdEx collective mode condensation nearly doubles (`top1_var_frac_ab = 0.279 -> 0.382 -> 0.534`), accompanied by rising linear-response-to-AdEx top-mode overlap (`0.025 -> 0.123 -> 0.400`).
  - However, without laminar-specific spectral optimization, these condensed collective modes remain misaligned with the empirical SL template (`V1_r_ab = +0.348 -> -0.219 -> -0.342`, `ov_adex_tgt = 0.373 -> 0.008 -> 0.003`).
- **Controlled $2\times 2\times 2$ Cross-Area Operator Swaps & Shapley Attribution (`G_max = 2.0`, `shapley_sum_err < 1e-16`):**
  - For `V1 -> V4_IT_macaque` (`r_ab`: `0.9291 -> 0.7071`, `total_delta = -0.2220`): morphology (`shapley_M = -0.0370`), Chen 2023 abundance (`shapley_P = -0.0763`), and compensatory circuit dynamics (`shapley_C = -0.1087`); for `r_gm40` (`0.0809 -> 0.4346`, `+0.3537`): `shapley_M = +0.1125`, `shapley_P = -0.1015`, `shapley_C = +0.3427`.
  - For `V1 -> dlPFC_macaque` (`r_ab`: `0.9291 -> 0.8069`, `total_delta = -0.1223`): `shapley_M = -0.0367`, `shapley_P = -0.1060`, `shapley_C = +0.0204` (`int_MC = +0.1238`); for `r_gm40` (`0.0809 -> 0.6752`, `+0.5943`): `shapley_M = +0.4910`, `shapley_P = -0.1291`, `shapley_C = +0.2324`. Preserved LOAO `holdout_V4_IT_macaque`: `r_ab = 0.2324`, `r_gm40 = 0.3760`.

### 2.14 Mode-Selective Biophysical Sweep (`MS0..MS4`) & 5-Point Ephaptic Sweep (`mode_selective_and_ephaptic_sweep_v1.json`)
- **Spectrum-Blind Mode-Selective AdEx Sweep (`MS0..MS4`, $N=1{,}200$, $n=2$ seeds, ZERO spectral optimization):**
  - Individual biophysical mechanisms selectively steer dominant-mode spatial loading in opposite directions: laminar-selective recurrence (`MS1`: $D\to D\ 3\times$, $S\to S\ 2\times$, cross-layer $0.35\times$) raises superficial $\gamma$ loading (`u1_S_over_D_loading_gm40 = 9.24`, `V1_r_gm40 = +0.150`), whereas structured laminar adaptation (`MS3`: $S_E\ 0.3\times$, $D_E\ 2.5\times$) concentrates $\alpha/\beta$ power in deep layers (`u1_D_over_S_loading_ab = 6.68`, `V1_r_ab = +0.394`) while collapsing $\gamma$ loading (`0.030`, `V1_r_gm40 = +0.025`). Combining all mechanisms (`MS4`) raises peak $\alpha/\beta$ resolvent gain (`1.733`, `top1_var_frac_ab = 0.312`) without co-localizing both motifs (`V1_r_ab = -0.009`, `V1_r_gm40 = +0.112`).
  - *Mandatory qualifications:* (a) $\min_\omega \sigma_{\min}(\mathbf{I} - \mathbf{L}(\omega))$ (`0.439` in `MS0` to `0.362`/`0.372` in `MS1`/`MS4`) is an unstructured singular-value margin only, **NOT** a complete Nyquist stability certificate; (b) `MS3`/`MS4` linear $\mathbf{L}(\omega)$ uses nominal open-loop susceptibility $\chi_{\mathrm{nom}}(\omega)$ as a uniform reference.
- **5-Point Ephaptic Sweep ($g_{\mathrm{eph}} \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$):**
  - *Linear circuit ($G_{\max}=0.5$):* Acute ephaptic feedback destabilizes the frozen SL circuit ($\max\mathrm{Re}(\lambda_{\mathrm{DC}}) = -29.08 \to +959.19 \to +4{,}531.31~\mathrm{s}^{-1}$; $10\times$ sensitivity $+47{,}216.1~\mathrm{s}^{-1}$) and collapses `V1_r_ab` (`+0.9601 -> +0.0424..+0.0461`), whereas independent reoptimization restores Hurwitz stability ($\le -5.01~\mathrm{s}^{-1}$) and high correspondence at moderate coupling (`0.8880 / 0.8117` at $g_{\mathrm{eph}}=0.50$).
  - *Spiking AdEx `MS4` acute (`seed=0`, $\alpha_{\mathrm{eph}} \in [0, 1]$):* Invariant across all five levels (`V1_r_ab = -0.1830`, `V1_r_gm40 = +0.0715`, `mean_E_rate = 2.656 Hz`, `all_finite = true`).

### 2.15 Ephaptic Physical Closure & Population-Specific Measured Susceptibilities (`ephaptic_physical_closure_and_pop_chi_v1.json`)
- **Root-Cause Audit & Physical Closure of `v2.12` Linear–Spiking Discrepancy:**
  - `v2.12` exhibited an apparent discrepancy (linear $\max\mathrm{Re}(\lambda_{\mathrm{DC}}) = -29.08 \to +4{,}531.31~\mathrm{s}^{-1}$ vs.\ invariant spiking AdEx `MS4`) due to two verified implementation mismatches: (1) `spiking_implementation_inactivity` (`alpha=0.0` passed to `build_eph1_operators_for_emergence_spec`, leaving `C_eph == 0`), and (2) `linear_coupling_unit_mismatch` ($15.0 / \tau_p \sim 1{,}500~\mathrm{s}^{-1}$ scaling on a Frobenius-normalized matrix instead of `eph1`).
  - Under corrected `eph1` physical operators (`C_eph_max_abs > 0` for all $\alpha > 0$), spiking AdEx `MS4` (`seed=0`) is **not** bit-identical (`40,196` spike diffs at $\alpha=1.0$), yet induced polarization is $\mu\mathrm{V}$-scale at $\alpha=1.0$ (`dV_rms = [0.00105, 0.00098, 0.00561]`~mV, `dV_peak = 0.00646`~mV, `I_eph/I_syn = 0.00021`, `I_eph/I_leak = 0.00047`), leaving `V1_r_ab = -0.226`, `V1_r_gm40 = +0.076` (and remaining finite even at $\alpha=500$: `dV_rms = 2.806`~mV, `dV_peak = 3.260`~mV, `V1_r_ab = -0.243`).
  - Dimensionally matching the linear `MS4` model via exact `eph1` operators + measured $\chi_{\mathrm{pop}}(\omega)$ reconciles both models: $\max_\omega \rho(\mathbf{L}_{\mathrm{eph}}) = 6.33\times 10^{-5}$ at $\alpha=1.0$ ($0.0317$ at $\alpha=500$), and the unstructured singular-value margin $\min_\omega \sigma_{\min}(\mathbf{I}-\mathbf{L}_{\mathrm{tot}})$ remains $0.3753$--$0.3762$ (qualified as NOT a complete Nyquist stability certificate).
- **Acute Removal & Matched Generic Perturbation Control ($G_{\max}=0.5$):**
  - Reoptimized at $g_{\mathrm{eph}}=0.50$: `V1_r_ab = 0.8880, V1_r_gm40 = 0.8117` ($\max\mathrm{Re}(\lambda_{\mathrm{DC}}) = -5.99~\mathrm{s}^{-1}$); acute removal ($g_{\mathrm{eph}} \to 0$) drops `V1_r_ab` to `0.4215` ($-38.98~\mathrm{s}^{-1}$), whereas $n=5$ Frobenius-matched random perturbations yield $0/5$ Hurwitz stability (`max_re_eig_dc_mean = +11,525.95 s^-1`, `V1_r_ab = -0.2104 +- 0.0580`).
- **Population-Specific Measured $\chi_{\mathrm{pop}}(\omega)$ & Closed-Loop $\mathbf{G}_{\mathrm{cl}}(\omega)$ (`MS0`, `MS1`, `MS3`, `MS4`):**
  - Simultaneous 9-probe open-loop measurements at exact operating DC currents directly capture adaptation shifts (`MS3` $\chi_{\mathrm{pop}}(20~\mathrm{Hz})$: `S_E` rises $78.17 \to 153.36~\mathrm{Hz/nA}$ while `D_E` drops $133.39 \to 81.02~\mathrm{Hz/nA}$). In `MS4`, $\alpha/\beta$ top-mode overlap improves (`0.115 -> 0.170`), yet $\mathbf{G}_{\mathrm{cl}}$ vs.\ $(\mathbf{I}-\mathbf{L}_{\mathrm{pop}})^{-1}\mathrm{diag}(\chi_{\mathrm{pop}})$ relative Frobenius error at $20~\mathrm{Hz}$ remains `0.954`--`1.049`, showing single-population linear response does not fully capture closed-loop nonlinear spike-train coupling.

### 2.16 Lock-In Conductance-Shunting Audit & Chi-Guided Joint Realizations (`lockin_chi_shunting_and_joint_realizations_v1.json`)
- **High-SNR Lock-In Demodulation & Conductance-Shunting Audit (`MS0`, `MS4`, `seed=0`, `10 s` eval):**
  - 9-tone sinusoidal lock-in demodulation (`SNR = 11.80/6.31` for `MS0`, `9.84/5.85` for `MS4` at `20/60 Hz`) reduces the `20 Hz` full $9\times 9$ closed-loop response prediction error $\mathbf{G}_{\mathrm{cl}}$ from `0.954`--`1.049` (broadband Welch) down to `0.337` (`MS0`, diag `0.212`) and `0.411` (`MS4`, diag `0.242`), proving the earlier `~1.0` error was predominantly finite-sample Welch variance.
  - Adding exact mean synaptic shunting conductance (`mean_g_syn_nS_E = 6.19` nS in `MS0`, `5.82` nS in `MS4`) lowers open-loop $\chi(20~\mathrm{Hz})$ (`S_E: 77.82 -> 65.91` in `MS0`; `94.90 -> 56.75 Hz/nA` in `MS4`) and yields `full_rel_frob = 0.354` (`MS0`) and `0.472` (`MS4`), isolating a `~34%`--`47%` residual nonlinear/spike-synchrony gap.
- **$\chi_{\mathrm{pop}}$-Guided Constrained Joint Realizations (`J0..J3`, $N=1{,}200$, $n=3$ seeds, ZERO spectral optimization):**
  - Decoupling `D_PV -> D_E` suppression and boosting deep drive (`J1_chi_balanced_op`, `J2_laminar_EI_decoupled_rec`) restores `D_E` firing rate (`1.13 -> 2.45 -> 3.47 Hz`) and raises deep $\alpha/\beta$ mode loading (`u1_D_over_S_loading_ab = 0.026 -> 0.236 -> 1.714`) and blind V1 LFP $r_{\alpha\beta}$ (`+0.026 -> +0.161 -> +0.205`, $r_\gamma = +0.053$), whereas `J3_chi_guided_sparse_pathway` drops $r_{\alpha\beta}$ to `-0.003`. Without spectral/inter-laminar phase coordination, none reaches $r_{\alpha\beta}, r_\gamma \ge 0.60$.

### 2.17 Herrera-Aligned Macaque-Ephaptic Reconstruction Phase 2 (`lansa_herrera_phase2_v1.json`)
- **Spectrum-Blind Hypothesis Progression (`N=1,350`, `n=3` seeds `[0, 1, 2]`, `eph1` `alpha=1.0`, `cached_jit_bit_identical=true`):**
  - `H0_untrained_async`: $D/S_{\alpha\beta} = 0.726 \pm 0.114$, $M/D_{\gamma} = 1.937$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00012$, $g_{\mathrm{rec}}/g_{\mathrm{ext}} = 0.008$.
  - `H1_like_to_like_tuned` (Gabor-tuned LGN + like-to-like $E\to E$): $D/S_{\alpha\beta} = 0.711 \pm 0.066$, $M/D_{\gamma} = 2.192$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00833$ ($67\times$ synchrony increase).
  - `H2_physiologic_rec_balance` (spectrum-blind 6-iter spontaneous rate homeostasis + elevated recurrent weights): $D/S_{\alpha\beta} = 1.179 \pm 0.038$, $M/D_{\gamma} = 1.912$, $g_{\mathrm{rec}}/g_{\mathrm{ext}} = 0.021$.
  - `H3_canonical_macaque_ephaptic` (`H1 + H2 + eph1 alpha=1.0`): $D/S_{\alpha\beta} = 1.204 \pm 0.032$, $M/D_{\gamma} = 1.693$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00504$, `L2/3_E=1.86 Hz, L4_E=3.99 Hz, L5/6_E=4.99 Hz, L4_PV=17.95 Hz` (all inside Herrera 2026 reference ranges), `LGN_gm_ratio = 2.15`.
- **Full Herrera Coverage, `eph1` & Finite-Size Scaling on `H3`:**
  - `SL_map` preservation across spontaneous, 8 grating directions (`0..315 deg`), and natural-scene $1/f^2$ drift: `r = 0.777, SSIM = 0.775` (spont vs. grating), `r = 0.725, SSIM = 0.721` (spont vs. natural).
  - 6-point contrast (`0.05..0.80`), 6-point TF (`1..30 Hz`), 3 whole-column + 7 layer-specific silencing conditions, L4 isolation/silencing + `PV<->SST` & `L4<->D` swaps (`n=3`), `eph1` ablations (`alpha=0, 1, 20`: deep `dV_eph_rms = 0.000 -> 0.0074 -> 0.1482 mV`, `C_eph_max_abs > 0` for `alpha > 0`), and 3-point finite-size scaling (`N=1,350 -> 2,700 -> 4,050`: $D/S_{\alpha\beta} = 1.226 \to 1.549 \to 1.492$, $M/D_\gamma = 1.493 \to 2.448 \to 3.015$).
  - *Mandatory qualifications:* (a) Physical Kirchhoff V1 forward LFP correlations remain `V1_r_ab = -0.024..-0.231` (`V1_r_gm40` rises `-0.111 -> +0.274` at `N=4,050`), confirming an open spike-rate-to-LFP projection gap; (b) `min_sv_margin = 0.849` (`is_complete_nyquist_certificate: false`).

### 2.18 Herrera-Aligned Phase 3 Spectral/Operator Decomposition & 10-Point Ephaptic Sweep (`lansa_herrera_phase3_v1.json`)
- **Frozen-Trajectory Decomposition (`n = 3` seeds, `cached_jit_bit_identical = true`, `max_closure_rel_err = 6.17e-16`):** `D0` diagonal power (`r_gm40 = +0.4994 +- 0.0088`) collapses under `D1` off-diagonal magnitude (`r_gm40 = -0.0349 +- 0.0490`) and `P_endog` (`r_ab = -0.1006 +- 0.0398`, `r_gm40 = +0.0845 +- 0.0642`); morphological dispersion accounts for `38.30%` ($\alpha/\beta$) and `52.01%` ($\gamma$); E--I cross-cancellation is `-8.03%` ($\alpha/\beta$) and `-2.84%` ($\gamma$). Isolated currents (`AMPA_ext +0.3324`, `AMPA_rec +0.3410`, `GABA_PV +0.1474`, `GABA_SST +0.1927`) each correlate positively while their full sum cancels; frozen deep scaling `kappa_D = 2x` rescues `V1_r_ab` (`-0.101 -> +0.596 +- 0.042`).
- **10-Point Ephaptic Sweep (`alpha in [0, 50]`):** `alpha = 0.10` (`dV_rms_D = 0.0007 mV`) triggers `39,294` spike diffs (`VR = 2.007`), saturating through `alpha = 50.0` (`39,312` diffs, `VR = 2.027`, `dV_rms_D = 0.3704 mV`), while `D/S_ab` stays invariant (`1.055..1.395`); `chaos_control_1e4pA_kick` yields `0.0` spike diffs.

### 2.19 Herrera-Aligned Phase 4 Positive-Control Audit, Quadratic $\kappa_D$, and Physiological Realizations (`lansa_herrera_phase4_v1.json`)
- **Graded Positive-Control Audit (`n = 3` seeds, `cached_jit_bit_identical = true`):** 7-level single-neuron kick ladder (`0..10,000 pA`, `0` pre-kick diffs) proves `1e-4 pA` was sub-float32-ULP (`dV0 = 0.0 mV`), subthreshold kicks (`0.01..10.0 pA`) evoke proportional `dV0` (`4.58e-5..4.81e-2 mV`) with `0` spike diffs, `100 pA` crosses threshold (`0.67` mean diffs / `2` in `1/3` seeds at `790.80 ms`), and `10,000 pA` diverges immediately (`500.27 ms`, `33,748` diffs, `VR_norm = 0.693`), while macroscopic `D/S_ab` remains invariant (`1.121` vs. `1.17..1.34` across `alpha_eph in [0, 50]`).
- **Exact Quadratic $\kappa_D$ Closure (`max_quad_closure_rel_err = 4.12e-16`):** Across $\kappa_D \in [0.5, 8.0]$, `kappa_D = 2.0` rescues `V1_r_ab` (`-0.101 -> +0.596 +- 0.042`) via $\kappa_D^2 P_D$ (`82.6%`), while the global $2\kappa_D$ cross-term cancels between superficial (`-3.81e3`) and deep (`+5.68e3`) contacts.
- **Kirchhoff-Conserving Physiological Realizations (`max_kirchhoff_err <= 1.67e-16`):** `P2` distal apical tuft $\mathrm{AMPA}_D$ recovers `V1_r_gm40 = +0.808 +- 0.033`; `P4` combined (`P1+P2+Chen2023`) flips deep alpha/beta dipole polarity (`V1_r_ab = -0.843 +- 0.013`); live spectrum-blind `P5_live_deep_slow_rec` (`1.8x D_E->D_E`, $\tau_{\mathrm{AMPA},D} = 6.0\text{ ms}$) preserves Herrera spiking ratios (`D/S_ab = 1.302`, `M/D_gm = 2.440`) and lifts baseline `P0_V1_r_ab` to `+0.374 +- 0.067`.

### 2.20 Herrera-Aligned Phase 5 8-Seed P5 Mechanistic Decomposition (`lansa_herrera_phase5_p5_decomp_v1.json`)
- **6-Arm $n = 8$-Seed (`[0..7]`) Decomposition (`cached_jit_bit_identical = true`, `max_kirchhoff_err = 1.18e-16`):**
  - `F00_H3_baseline`: `D/S_ab = 1.205`, `P0_V1_r_ab = -0.053 +- 0.028`; `F10_WDD_only`: `1.556`, `-0.029` (`p_sf = 0.484`); `F01_tauAMPA_colwide_only`: `1.126`, `+0.195` (main effect `+0.285 +- 0.045`, `p_sf = 0.0078`, `8/8` positive); `F11_full_P5_rehomeo`: `1.249`, `+0.293 +- 0.045` (`F11 - F00 = +0.345`, `p_sf = 0.0078`).
  - `F11_no_rehomeo_fixed_ext` collapses spiking `D/S_ab` to `0.819 < 1.0` (`D_E = 23.8 Hz`) despite `P0_V1_r_ab = +0.382`, proving Siegle re-homeostasis is required to preserve the Herrera spiking motif.
  - `F11_deep_only_tauAMPA_D` achieves `D/S_ab = 1.787`, `M/D_gm = 2.283`, and `P0_V1_r_ab = +0.163 +- 0.038` (`F11_deep_only - F00 = +0.215`, `p_sf = 0.0078`, `8/8` positive).

### 2.21 Spectrum-Blind Emergence Diagnosis (`emergence_failure_diagnosis_v1.json`)
- Baseline recurrent-to-external excitatory ratio `g_rec_E / g_ext <= 0.0133` (`0.01325` in `D`, `B0`).
- Within the tested `I1` recurrent-excitation interventions on the `B0` baseline (`I1` in `0.223–0.314`), strengthening recurrent excitation recovers deep alpha/beta organization (`r_ab = +0.550`, `10–30 Hz` power `+4.09 dB`) while degrading gamma correspondence (`r_gm40 = +0.058`).

### 2.22 Phase 6 Closure: Conductance vs. Kinetics, Joint Two-Band LFP & Ephaptic Utility (`lansa_herrera_phase6_kinetics_and_joint_v1.json`, `ephaptic_functional_utility_v1.json`)

1. **Conductance-Integral vs. Kinetics Separation ($n=8$ seeds `[0..7]`):** At $\Delta t = 0.2\text{ ms}$, slowing $\tau_{\mathrm{AMPA}}$ from $2\text{ ms}$ to $6\text{ ms}$ multiplies the discrete conductance integral by $R_A = 2.902723$. Area-preserving $2\times 2$ decomposition establishes that $2.903\times$ conductance scaling drives `P0_r_ab` recovery ($+0.244\pm 0.054$ main effect, $p_{\mathrm{sf}} = 0.0156$, $7/8$ positive; `A00 = -0.059`, `A10 = +0.242`), whereas slowing $\tau_{\mathrm{AMPA}}$ at matched charge integral slightly reduces it ($-0.075\pm 0.017$ main effect, $p_{\mathrm{sf}} = 0.0078$; `A01 = -0.077`).
2. **Simultaneous Two-Band Recovery:** Applying distal apical-tuft targeting to the column-wide strengthened circuit ($\tau_{\mathrm{AMPA,rec}} = \tau_{\mathrm{AMPA,ext}} = 6\text{ ms}$) yields simultaneous positive LFP correspondence ($r_{\alpha/\beta} = +0.153$, $r_\gamma = +0.756$).
3. **Ephaptic Calibration & Budgeted Utility Frontier ($n=5$ seeds `[0..4]`):** Endogenous $\alpha_{\mathrm{eph}}=1.0$ ($E_{\mathrm{rms,D}} = 0.0613\text{ mV/mm}$) produces $39{,}302$ spike differences matched by a phase-randomized surrogate ($39{,}222$ diffs) and yields null/negative discrimination gains ($\Delta J^* = -0.021\text{ to }-0.548\,d'$) under $\bar{r}_E \le 5.5\text{ Hz}$.

### 2.23 Phase 7 Fable P0 Resolution (`lansa_herrera_phase7_fable_p0_v1.json`)

1. **Rate-Matched Poisson & 25 ms Jitter Surrogates ($n=8$ seeds, $20$ surrogates/seed):** `H3_Grating_C0p8` raw $D/S_{\alpha/\beta}=1.133$ drops to $0.773$ after Poisson normalization ($p_{\mathrm{sf}}=0.211$ vs `H0_CalibratedRatesOnly_Grating` $0.888$), showing baseline raw $D/S>1$ reflects imposed firing-rate ratios. L4 $\gamma$ shows genuine $1.279\times$ excess above Poisson, and $2.903\times$ AMPA conductance (`A10`) drives genuine $\alpha/\beta$ excess ($2.528\times$ S, $2.464\times$ D, band crossover $1.490$).
2. **Thinned In-Degree Scaling ($n=5$ seeds):** Doubling $N=1{,}350\to 2{,}700$ while thinning in-degree ($15.12\to 8.25$) lowers L4 $\gamma$ excess from $1.322\times$ to $1.077\times$.
3. **Unified Van Rossum ($\tau=20\text{ ms}$, $n=3$) & Held-Out $n=30$ Discrimination:** `kick_1e4pA = 0.680 ± 0.014` vs `endogenous_alpha1 = 0.849 ± 0.003` and `active_surrogate_alpha1 = 0.848 ± 0.004`. Held-out $d'$ is negative/below chance across all acute and active-surrogate arms ($-0.701$ to $-1.221$, `acc = 0.283–0.400`, baseline $\alpha=0$ `-1.126 ± 0.278`), with no arm differing from baseline beyond $\pm 1.5$ combined SE; $\bar{r}_E \le 3.92\text{ Hz}$ is $0/3$ feasible and $\le 5.50\text{ Hz}$ is $3/3$ feasible ($d' \in [-0.972, -0.877]$).

---

## 3. Seven Mandatory Scientific Qualifications

1. **Reconstruction vs. Preceding-Sample Prediction:** Contemporaneous (`k=0`) synaptic-current FIR fits (`0.9994`) represent instantaneous field reconstruction, not prediction from preceding samples (`k=1` `0.2054`), and establish no causal identification.
2. **Joint Geometry & Covariance Dependence:** Deep-layer apical geometry alone does not determine `r_ab`; superficial/middle-layer geometry (`S x M x D`) and cross-layer source covariance (`diag` vs `full`) jointly govern the profile.
3. **Morphological Dispersion vs. Neuronal Source Coherence:** `coherent_incoherent_norm_check.json` and `coherence_vs_dispersion_analysis.json` apply a common source covariance $S(f)$ across heterogeneous morphological transfer functions $K_m$; $\rho$ is a normalized cross-covariance coefficient, distinct from magnitude-squared coherence ($\mathrm{MSC}$). Endogenous covariance in `endogenous_source_covariance_v1.json` is measured directly from simulated spikes/currents (`MSC` null floor `~0.0556` vs. $\hat{\rho}_{\mathrm{endog}}$).
4. **Passive Cable Limits:** Anatomically constrained passive Rall cables alone fail to rescue the SL motif under incoherent ($\rho = 0$) populations.
5. **Bounded Recurrent Excitation Trade-off:** In the tested `I1` recurrent-excitation interventions on the `B0` baseline, stronger recurrent excitation (`0.223–0.314`) improves deep alpha/beta at the expense of gamma correspondence (`r_gm40 = +0.058`); this trade-off is bounded to those tested interventions.
6. **Inverse Non-Identifiability:** LFP inversion is fundamentally ill-posed under Kirchhoff conservation without morphological and physiological priors; CSD vs. LFP SNR depends on source correlation length.
7. **Frozen Manuscript Boundary:** `paper/jomission_lansa/` through `paper/jomission_lansa_v2_9/` and `paper/jomission_fixation_v1/` are frozen historical records and remain untouched.

### 3.1 Phase 7 Additive Qualification — Rate-Normalized vs. Raw Spiking Ratios

- **Rate-Normalized vs. Raw Spiking Ratios:** Phase 7 Poisson/jitter surrogate normalization (`D/S_ab = 0.773 < 1`, §2.23) qualifies earlier raw `D/S_ab > 1` ratios (§2.17, §2.20) as reflecting imposed baseline firing-rate differences rather than intrinsic $\alpha/\beta$ synchronization (which emerges only under `2.903x` AMPA conductance scaling).

---

## 4. Read-Only Frontend Editorial Blueprint (Derived from `v2.9` Audit)

When a future manuscript revision is authorized beyond `v2.9`, apply these non-destructive editorial transformations:
1. **Purge internal chronology & audit jargon:** Remove "withdrawing an earlier claim/artifact/stall," "repaired guide tube" / `corrected gt200`, `sealed cohort`, `qualified`, `parity err`, and `(v2)` banners. Replace `E0`–`E4` with descriptive biological arm names and `R0`–`R6` in prose with physical step names.
2. **Tighten Abstract & Results around Q1–Q4:** Move `dt = 0.1 ms`, `p_floor = 0`, `0.0039 pA`, `15,646 pA`, and `5 ms blocked-CV FIR` hyperparameters out of the Abstract (`main.tex:33`) into Methods/Supplement. Introduce forward LFP referencing before comparing proxy vs. LFP across emergence arms (`main.tex:74`), and split `Results 4` (`main.tex:120–185`) into *(4a) Compartment Routing & Apical Geometry* and *(4b) Inverse Observability & CSD Limits*.
3. **Repair `figS28` & `supplement.tex:446` mismatch:** Include `E3` and `VIP` (with `L2/3, L4, L5/6` labels) in `figS28A`, align `figS28C–D` with `supplement.tex:446` (or update the caption to match `r_gamma` + `L4 dB over 1/f`), and remove `(v2)`.
4. **Fix matplotlib typography (`fig3`–`fig8`, `figS29`):** Render proper mathtext (`$r_{\alpha\beta}$`, `$I_{m,s}$`, `$\phi_{\mathrm{ref}}$`, `$|G_{\mathrm{L4}\to\mathrm{L2/3}}(f)|$`), replace `I_m === 0` with `$I_m \equiv 0$`, remove `RhoTest` / `zero negative R2` / `Qualified`, and define `k=0` / `k=1` in `figS29` and `supplement.tex:453, 516`.

---

## 5. Test-Tier Baseline Classification (Observed, Non-Hardening)

Failures observed during an unflagged bare `pytest tests` run are classified against `manifests/test_tiers.json` and known baselines (no full-suite pass is claimed; no unrelated hardening campaign is initiated):

| Test | Declared Tier | Observed Behavior | Classification |
|---|---|---|---|
| `tests/test_harness_state.py::test_test_tiers_consistent` | Tier 0 (`401/402` Tier-0 pass) | Fails asserting `tests/test_lansa_p0_geometry_and_emergence_diagnosis.py` is not Tier 3 | Pre-existing regex false positive (`json\.dump` matching read-only `json.dumps` at `test_lansa_p0_geometry_and_emergence_diagnosis.py:30`, from `65f261e`) |
| `tests/test_hdp_scale.py` | Tier 3 (explicitly ignored in Tier 2) | Fails with `SealedArtifactWriteError` on `results/hdp_scale_shape_s*.json` | Expected seal-guard enforcement (`ENV-BATTERY-REWRITES-RESULTS`) when run outside an authorizing TODO |
| `tests/test_adex_hdp_adaptation.py` | Tier 1 | Passes `8/8` standalone and `30/30` with `test_activity_balance*.py` | CPU-only `jaxfne 0.5.8` venv; bare whole-tree failure was order/cross-contamination outside declared Tier 1/2 invocations |
| `tests/test_hdp_integration.py` | Tier 1/2 simulating | Passes `2/2` standalone | Same whole-tree cross-contamination artifact; not a standalone HDP regression |
| `tests/test_hdp_attractor.py` | Tier 1/2 simulating | Passes `36/36` standalone | Same whole-tree cross-contamination artifact; not a standalone HDP regression |

# SPEC_P9_E1_FROZEN: Frozen Pre-Execution Specification for E1 (Endogenous Ephaptic Coupling Sweep)

**Date:** 2026-12-16  
**Status:** FROZEN PRE-EXECUTION SPECIFICATION — Pending Owner Authorization for E1 Execution (NO E1 simulations executed)  
**Pre-E1 Calibration Receipt:** `results/lansa_divergence/lansa_p9_e0_pre_e1_closure_v1.json`  
**Supersedes E1 Section of:** `docs/programme/SPEC_P9_EPHAPTIC_E0_E1_PHYSIOLOGICAL_SWEEP_2026-12-16.md` (historical E0 draft preserved)

---

## 1. Scientific Question & Non-Equivalence Statement

> Does physiological endogenous ephaptic field coupling, calibrated with explicit separation of geometric kernel, spatial current covariance, and cellular susceptibility, materially alter the collective dynamics and functional responsiveness of an otherwise fixed cortical circuit?

**Explicit Non-Equivalence Ruling:**
- Neither $\alpha_{\mathrm{eph}} = 1$ (evaluated on `EPH-1`'s finite $R_{\mathrm{eph1}} = 89.21\;\mu\text{m}$ disc) nor historical $\alpha_{\mathrm{eph}} = 20$ (scalar, layer-blind stress test) is equated with physiological coupling without independent calibration (`alpha_1_equals_physiological: false`, `alpha_20_equals_physiological: false`).
- All sheet extrapolations explicitly distinguish **RMS amplitude amplification** $A_{\mathrm{RMS}} = \sqrt{S_E(R_{\mathrm{sheet}}) / S_E(R_0)}$ from **power amplification** $A_{\mathrm{power}} = S_E(R_{\mathrm{sheet}}) / S_E(R_0) = A_{\mathrm{RMS}}^2$.

---

## 2. Frozen Circuit, Observation Operator & Matched Seeds

- **Circuit:** Frozen P8 `Baseline` (`N = 5,000`, `N_E = 4,490`, `S/M/D = 1,400 / 2,250 / 1,350`, `sigma_xy = 0.20 mm`, intralaminar PV, 3D axonal delays, `w_rec_scale = 1.0`, fixed calibrated `ext_hz`, zero reoptimization).
- **Integration:** `dt = 0.2 ms`, `duration_ms = 5,000.0 ms`, `discard_ms = 1,000 ms`.
- **Observation Operator:** Fixed `O1_LSA_excl0.030` (analytical finite Line-Source Approximation, `rho_excl = 0.030 mm`, zero `r0` softening).
- **Matched Seeds:** `SEEDS = [1001, 1002, 1003]` (`n = 3` initially; pre-declared expansion to `n = 5` `[1001..1005]` **only** if E1 reveals a borderline non-null effect requiring narrower seed precision). Every arm uses identical per-seed connectivity and identical per-seed external Poisson input realizations.

---

## 3. Biological-Density Compensation Consistency Rule

- **Area-Density Reconciliation (E0-C2):** LANSA's simulated $R_{\mathrm{lansa}} = 800\;\mu\text{m}$ column has areal density $n_{\mathrm{sim}} = 2{,}486.80\text{ mm}^{-2}$, giving $\eta = n_A / n_{\mathrm{sim}} = 80.425\times$ relative to biological density $n_A = 200{,}000\text{ mm}^{-2}$.
- **Double-Counting Guard:** `eph1.field_operator(sizes)` **already** evaluates at biological areal density $n_A = 200{,}000\text{ mm}^{-2}$ inside $R_{\mathrm{eph1}} = 89.21\;\mu\text{m}$. Multiplying `eph1` by $\eta = 80.425\times$ would double-count biological density and is strictly forbidden (`apply_eta_multiplier_to_eph1: false`).
- **Synaptic In-Degree Consistency:** Across $\eta$-scaling regimes (`fixed_kin_fixed_w`, `prop_kin_balanced_inv_sqrt`, `prop_kin_meanfield_inv`, vs. unrescaled `prop_kin_fixed_w`), fixed firing rates without retuning hold only under fixed $k_{\mathrm{in}}$, balanced $1/\sqrt{K}$, or mean-field $1/K$ (verified empirically in P8 `block3_indegree_weight_sweep`). Therefore, macro-sheet extrapolation of `eph1` applies **only** the coherence-resolved radial factor $\Gamma_k(\omega; \mathcal{R})$ from $R_{\mathrm{eph1}} = 89.21\;\mu\text{m}$ to $R_{\mathrm{sheet}} = 25\text{ mm}$ at fixed $n_A$ and fixed per-cell currents.

---

## 4. Empirical Spatial Current Covariance & Amplification Brackets

Estimated read-only from frozen `results/lansa_divergence/lansa_p6_exact_spatial_and_ablation_v1.json` (`radial_bins`, `N = 5,000`, `sigma_xy = 0.20 mm`) and `results/lansa_divergence/endogenous_source_covariance_v1.json` (`B0_baseline`, null-subtracted within-layer $\Delta\rho$):

| Source / Regime | $c_0$ | $\xi$ ($\text{mm}$) | Fit $R^2$ | Interpretation |
| --- | --- | --- | --- | --- |
| `independent` | $0.0$ | — | — | Uncorrelated point-dipole lower bound |
| `endog_floor_gm` (`B0_baseline` $\gamma$) | $0.002086$ | $0.200$ | — | Spatially-unclustered recurrent floor ($\gamma$) |
| `endog_floor_ab` (`B0_baseline` $\alpha/\beta$) | $0.000649$ | $0.200$ | — | Spatially-unclustered recurrent floor ($\alpha/\beta$) |
| `p6_within_gm` (Gaussian fit) | $0.2073$ | $0.3277$ | $0.9989$ | Empirical finite-$N$ $\gamma$ upper estimate |
| `p6_within_ab` (Gaussian fit) | $0.3395$ | $0.5102$ | $0.9906$ | Empirical finite-$N$ $\alpha/\beta$ upper estimate |
| `coherent_upper_bound` | $1.0$ | $\infty$ | — | Perfectly phase-locked cortical sheet bound |

*(Caveat: P6's finite-$N$ simulation at $n_{\mathrm{sim}} = 2{,}486.8\text{ mm}^{-2}$ inflates shared-input overlap inside $\sigma_{xy} = 0.20\text{ mm}$ relative to biological $n_A = 200{,}000\text{ mm}^{-2}$ at fixed $k_{\mathrm{in}}$; hence P6 provides an empirical upper estimate rather than a lower bound.)*

### Exact Sheet Amplification Factors from $R_{\mathrm{eph1}} = 89.21\;\mu\text{m}$ (`RMS` vs. `Power = RMS^2`)

| Regime | $\Gamma_{\mathrm{RMS}}$ (`S / M / D`) | $\Gamma_{\mathrm{power}}$ (`S / M / D`) | Predicted $E_{\mathrm{rms}}$ ($\text{mV/mm}$, `S / M / D`) | Predicted $dV_{\mathrm{rms}}$ ($\text{mV}$, nominal $K_{\mathrm{eph},E}=0.12\text{ mm}$, `[0.06, 0.24]` bracket) |
| --- | --- | --- | --- | --- |
| `independent` | `2.611 / 2.257 / 1.607` | `6.815 / 5.094 / 2.584` | `0.128 / 0.036 / 0.299` | `0.015 / 0.004 / 0.036` (`[0.008..0.031] / [0.002..0.009] / [0.018..0.072]`) |
| `finite_coherence_lower` | `6.575 / 5.808 / 3.474` | `43.226 / 33.738 / 12.067` | `0.322 / 0.093 / 0.646` | `0.039 / 0.011 / 0.078` (`[0.019..0.077] / [0.006..0.022] / [0.039..0.155]`) |
| `finite_coherence_p6_gamma` | `10.959 / 8.939 / 5.270` | `120.091 / 79.898 / 27.774` | `0.537 / 0.143 / 0.980` | `0.064 / 0.017 / 0.118` (`[0.032..0.129] / [0.009..0.034] / [0.059..0.235]`) |
| `finite_coherence_p6_ab` | `14.283 / 11.356 / 6.310` | `204.002 / 128.964 / 39.814` | `0.700 / 0.182 / 1.174` | `0.084 / 0.022 / 0.141` (`[0.042..0.168] / [0.011..0.044] / [0.070..0.282]`) |
| `coherent_upper_bound` | `28.338 / 20.463 / 9.465` | `803.062 / 418.737 / 89.578` | `1.389 / 0.327 / 1.760` | `0.167 / 0.039 / 0.211` (`[0.083..0.333] / [0.020..0.079] / [0.106..0.422]`) |

*(From $R_{\mathrm{lansa}} = 800\;\mu\text{m}$ with $r_{\mathrm{excl}} = 0.030\text{ mm}$, independent sheet amplification is `1.013x / 1.007x / 1.002x` RMS (`1.027x / 1.014x / 1.003x` power), finite-coherence P6 $\gamma$ is `1.047x / 1.031x / 1.012x` RMS (`1.095x / 1.063x / 1.024x` power), and coherent upper bound is `1.685x / 1.532x / 1.307x` RMS (`2.839x / 2.347x / 1.708x` power).)*

---

## 5. Reference Field-to-Membrane Coupling Operator & Frozen E1 Arms

The E1 coupling matrix is factorized explicitly via `build_reference_coupling_operator`:
$$\mathcal{C}_{\mathrm{ref}}[j, m] = g_{L,j}\, K_{\mathrm{eph}, c(j)}\, \Gamma_{k(j)}(\mathcal{R})\, e_{\mathrm{ref}}[k(j), m],$$
with nominal $K_{\mathrm{eph}, E} = 0.12\text{ mm}$ (bracket $[0.06, 0.24]\text{ mm}$) and $K_{\mathrm{eph}, \mathrm{PV/SOM}} = 0.0\text{ mm}$ (sensitivity bracket $[0.0, 0.03]\text{ mm}$).

**Frozen E1 Experimental Arms (matched seeds `[1001, 1002, 1003]`):**
1. **`E1-0` (Null baseline):** $\mathcal{C} = 0$, record $q$.
2. **`E1-IND` (Independent sheet reference):** $\mathcal{C}_{\mathrm{ref}}(\text{independent})$.
3. **`E1-FC-LO` (Finite-coherence lower recurrent reference):** $\mathcal{C}_{\mathrm{ref}}(\text{finite\_coherence\_lower})$.
4. **`E1-FC-EMP` (Finite-coherence P6 empirical reference):** $\mathcal{C}_{\mathrm{ref}}(\text{finite\_coherence\_p6\_gamma})$ and $\mathcal{C}_{\mathrm{ref}}(\text{finite\_coherence\_p6\_ab})$, plus $K_{\mathrm{eph},E} \in \{0.06, 0.24\}\text{ mm}$ sensitivity bracket.
5. **`E1-COH` (Coherent-sheet upper bound):** $\mathcal{C}_{\mathrm{ref}}(\text{coherent\_upper\_bound})$ — explicitly tagged as a theoretical upper bound, never as physiological calibration.
6. **Negative Controls:** Matched open-loop `q_replay` and time-shuffled `q_shuffle` for each active condition to separate closed-loop ephaptic feedback from additive field variance.

---

## 6. Primary Observables, Statistics & Stopping Gate

- **Five Primary Observable Dimensions:**
  1. Spectral organization (`r_ab`, `r_gm40`, `SSIM_100`, `l2_map_err`, `z_cross_mm`),
  2. Collective dynamics ($\mathrm{PR}_\gamma$, $\mathrm{PR}_{\alpha\beta}$, $M_{1,\gamma}$, $M_{1,\alpha\beta}$),
  3. Stability ($\lambda_{\mathrm{FTLE}}$, $\tau_{\mathrm{rec}}$, $\mathrm{CV}_{\mathrm{ISI}}$),
  4. Responsiveness (band-limited `2–150 Hz` susceptibility $\hat{\chi}(\omega)$),
  5. Resource efficiency (mean firing rates `E, PV, SST, VIP` and synaptic event rate).
- **Paired Inference:** Paired-seed contrasts vs. `E1-0` reported as `mean_delta ± sem_paired` with nominal `95% t-CI` (`df = n - 1`).
- **Stopping Gate:** If all five dimensions remain within pre-declared null bounds ($|\Delta\mathrm{SSIM}| < 0.02$, $|\Delta\mathrm{PR}_\gamma|/\mathrm{PR}_\gamma < 5\%$, $|\Delta\lambda_{\mathrm{FTLE}}| < 1\text{ s}^{-1}$, $|\Delta\bar{\chi}|/\bar{\chi} < 5\%$, $|\Delta r|/r < 2\%$) across `E1-IND` through `E1-FC-EMP` (and fail `q_replay` separation), **STOP at E1** and record a verified physiological null without running E2–E4.

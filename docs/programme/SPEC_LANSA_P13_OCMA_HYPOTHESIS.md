# LANSA-P13 Specification: 2×2 Factorial Dissection of Superficial Alpha/Beta Covariance Bias

**Status:** `AUTHORIZED — SEALED FOR EXECUTION (Owner Standing Authorization 2026-12-17)`  
**Date:** `2026-12-17`  
**Analytical Closure Receipt (Accepted):** `results/lansa_divergence/lansa_p13_ocma_triad_v1.json`, `results/lansa_divergence/fig_lansa_p13_ocma_triad.png` (verified by `tests/test_lansa_p13_ocma_triad.py`)  
**Execution Authority:** `jaxfne 0.5.17` (`manifests/current_state.json`, wheel digest `c0a211045f95`)

---

## 1. Exact Decomposition & Revised Mechanistic Interpretation

From `LANSA-P13` analytical closure (`max_abs_closure_err = 1.39e-16` across all 15 `LANSA-P12` per-seed realizations), extracellular power $P_L(b) = P_L^{\mathrm{self}}(b)\,M_L(b)$ with $R_0(b) = P_S^{\mathrm{self}}(b)/P_D^{\mathrm{self}}(b)$ satisfies **Theorem P13-M1**:
$$\Delta_{\theta-\alpha\beta} = \underbrace{\log_{10}\!\left(\frac{R_0(\theta)}{R_0(\alpha\beta)}\right)}_{\Delta_0 \text{ (self / observation geometry)}} + \underbrace{\log_{10}\!\left(\frac{M_S(\theta)}{M_S(\alpha\beta)}\right)}_{\Delta_{\mathrm{coh},S}} + \underbrace{\left(-\log_{10}\!\left(\frac{M_D(\theta)}{M_D(\alpha\beta)}\right)\right)}_{-\Delta_{\mathrm{coh},D}}$$

| `LANSA-P12` Arm | `Delta_0` (self) | `Delta_coh,S` (sup $\theta/\alpha\beta$) | `-Delta_coh,D` (deep $\alpha\beta/\theta$) | `Delta_coh` (net) | Cross-Ratio $\Gamma$ (req. $\Gamma^\star$) | `Delta_obs` |
|---|---|---|---|---|---|---|
| `A0_Uncoupled` | `+0.0361` | `-0.0783` | `+0.0994` | `+0.0211` | `1.050` (`1.163`) | `+0.0571` |
| `A1_FF_Only` | `+0.0361` | `-0.0783` | `+0.0994` | `+0.0211` | `1.050` (`1.163`) | `+0.0571` |
| `A2_MinDelay_Loop` | `+0.0266` | `-0.1873` | `+0.0129` | `-0.1743` | `0.671` (`1.189`) | `-0.1477` |
| `A3_PhysDelay_Loop` | `+0.0264` | `-0.1752` | `+0.1421` | `-0.0332` | `0.930` (`1.190`) | `-0.0068` |
| `A4_DispersedDelay_Control` | `+0.0188` | `-0.2157` | `+0.1576` | `-0.0581` | `0.896` (`1.211`) | `-0.0394` |

- **Revised mechanistic interpretation:** **Superficial alpha/beta covariance bias** ($\Delta_{\mathrm{coh},S} = -0.0783$ in `A0`, worsening to $-0.1752$ in `A3`) is the **dominant opposing contribution**, whereas **deep coherence already contributes favorably to inversion** ($-\Delta_{\mathrm{coh},D} = +0.0994$ in `A0`, $+0.1421$ in `A3`, exceeding `PROTO +0.1018` on its own).

### 1.1 Explicit Conceptual Separations
1. **Assumed susceptibility vs. measured firing rate vs. empirical susceptibility:** In the linearized `T0–T3` column ablations (`Var(D_E)/Var(S_E)` dropping `2.923 -> 0.994` when matching $\chi_D = \chi_S$, vs. `2.920` for `tau_PV,D: 8 -> 4 ms`), $\chi_p \propto \nu_p$ was an **assumed** linear-response scaling. Measured firing rate ($\nu_p$) is **not** identical to operating-point susceptibility ($\hat{\chi}_p = \partial \nu_p / \partial I_p$); execution must measure $\hat{\chi}_p$ directly in the nonlinear spiking circuit.
2. **Observation geometry vs. collective dynamics:** $\Delta_0$ and $R_0(b)$ reflect single-cell spectra projected through observation geometry ($L_D = 0.85$ vs. $L_S = 0.35\text{ mm}$, channel depths, $N_{\mathrm{eff},L}(b)$), whereas $M_L(b)$ and $\Gamma$ reflect collective cross-cell current covariance $\mathbf{S}_I(\omega)$. Both must be reported separately.

---

## 2. Frozen Minimal 2×2 Factorial Design (`Factor K × Factor R`)

To avoid confounding feedback-filter kinetics with `V1 S_SST` operating-point shifts (as a single composite arm would), we separate two orthogonal factors on the `D_rt = 30 ms` two-area (`V1 <-> V4`) circuit:

- **Factor `K` (Interareal `V4 D_E -> V1 S_SST` feedback-filter kinetics, charge-conserving):**
  - `K0`: `50/50 AMPA (2 ms) + NMDA (50 ms)` (`+1.98 dB` analytical $\theta/\alpha\beta$ selectivity).
  - `K1`: `100% slow NMDA (100 ms)` (`+10.19 dB` analytical $\theta/\alpha\beta$ selectivity; `+8.21 dB` advantage over `K0`).
- **Factor `R` (`V1 S_SST` operating-point drive adjustment):**
  - `R0`: Unadjusted `A0` baseline Poisson drive (`V1 S_SST` rises `3.78 -> 5.89 Hz` under feedback).
  - `R1`: `V1 S_SST` baseline Poisson drive adjusted **once** (pre-run, fixed across seeds) to hold `V1 S_SST` operating rate at the `A0` target (`~3.78 Hz` under active feedback).

| Arm | `Factor K` (FB Kinetics) | `Factor R` (`V1 S_SST` Rate) | Execution Status |
|---|---|---|---|
| `A0_Uncoupled` | None (`g_FF = g_FB = 0`) | Baseline (`~3.78 Hz`) | **Reused from `P12`** (exact `jaxfne 0.5.17`, digest `c0a211045f95`) |
| `F00 = (K0, R0)` | `50/50 AMPA(2ms)+NMDA(50ms)` | Unadjusted (`~5.89 Hz`) | **Reused from `P12 A3_PhysDelay_Loop`** (verified via 1-seed exact parity check before reuse) |
| `F01 = (K0, R1)` | `50/50 AMPA(2ms)+NMDA(50ms)` | Matched to `A0` (`~3.78 Hz`) | **NEW** (3 seeds) |
| `F10 = (K1, R0)` | `100% NMDA(100ms)` | Unadjusted | **NEW** (3 seeds) |
| `F11 = (K1, R1)` | `100% NMDA(100ms)` | Matched to `A0` (`~3.78 Hz`) | **NEW** (3 seeds) |

---

## 3. Frozen Observables, Primary Contrasts, Uncertainty & Resource Constraints

- **Required observables (full `per_seed` arrays persisted for `seeds = [1001, 1002, 1003]`):**
  1. Realized firing rates for all 12 V1 & V4 populations + residual `V1 S_SST` and `V1 S_E` rate mismatches vs. `A0`.
  2. Realized `V4 D_E -> V1 S_SST` feedback synaptic currents: tonic DC mean (pA), theta (`4–8 Hz`) and alpha/beta (`10–30 Hz`) PSD, and empirical `K1 - K0` $\theta/\alpha\beta$ selectivity gain (dB; manipulation check `>= 5.0 dB`).
  3. Empirically measured operating-point susceptibility ($\hat{\chi}_{S_E}, \hat{\chi}_{S_{\mathrm{SST}}}, \hat{\chi}_{D_E}$) via a small non-oscillatory DC step or broadband linear-response cross-spectral ratio (explicitly distinct from firing rate).
  4. Frequency-specific self vs. cross covariance decomposition ($\Delta_0$, $\Delta_{\mathrm{coh},S}$, $-\Delta_{\mathrm{coh},D}$, $\Gamma$, $M_S(\theta)$, $M_S(\alpha\beta)$, $M_D(\theta)$, $M_D(\alpha\beta)$), plus observation-geometry ($R_0$) vs. collective-dynamics ($M_S/M_D$) breakdown and `coh_V1SE_V4DE_theta`/`ab`.
- **Frozen primary paired contrasts (`n = 3`, `df = 2`, $t_{0.975,2} = 4.30265$; report mean $\Delta$, paired SEM, 95% $t$-CI, Cohen's $d_z$, and unadjusted multiplicity note):**
  - Main effect `K`: $\frac{1}{2}[(F10 - F00) + (F11 - F01)]$ on $\Delta_{\mathrm{coh},S}$, $-\Delta_{\mathrm{coh},D}$, and $\Delta_{\theta-\alpha\beta}$.
  - Main effect `R`: $\frac{1}{2}[(F01 - F00) + (F11 - F10)]$ on $\Delta_{\mathrm{coh},S}$, $-\Delta_{\mathrm{coh},D}$, and $\Delta_{\theta-\alpha\beta}$.
  - Interaction `K × R`: $(F11 - F10) - (F01 - F00)$.
  - Anchor contrasts vs. `A0_Uncoupled`: `F11 - A0`, `F10 - A0`, `F01 - A0`.
- **Resource constraints & guards:** `3 new arms × 3 seeds = 9 GPU runs` (`N = 10,000`, `~7–8 min` total on RTX A4000, `< 5 GB` VRAM, `< 4%` host RAM). Zero prescribed theta input, zero adaptive retuning across arms/seeds, and all empirical firewalls (`seed 2026`, OGLO, `media-2.xlsx`) preserved.

---

## 4. Frozen Decision Matrix (Including `INCONCLUSIVE` & Non-Automatic-Rival Rule)

| Outcome | Frozen Criterion | Permitted Inference |
|---|---|---|
| `K_RESCUE_SUPPORTED` | Main effect `K` on $\Delta_{\mathrm{coh},S} > +0.06$ (95% CI `> 0`), FB current selectivity gain `>= 5 dB`, $-\Delta_{\mathrm{coh},D} \ge +0.08$ | Feedback AMPA alpha/beta leakage materially drove `A3`'s superficial alpha/beta bias. |
| `R_OPERATING_POINT_SUPPORTED` | Main effect `R` on $\Delta_{\mathrm{coh},S} > +0.06$ (95% CI `> 0`) while `K` main effect CI spans `0` | `V1 S_SST` tonic operating-point shift drove `A3`'s superficial alpha/beta bias. |
| `JOINT_EFFECT_SUPPORTED` | Both `K` and `R` (or `K × R` interaction) have 95% CIs `> 0` on $\Delta_{\mathrm{coh},S}$ | Both feedback kinetics and `S_SST` operating point contribute. |
| `RESCUE_FAILED_BOUNDED` | `F11 - F00` upper 95% CI `< +0.05` AND `F11` $\Delta_{\mathrm{coh},S} \le -0.05$ (with manipulation checks passing) | Refutes **only** this tested feedback-kinetics / `S_SST`-operating-point rescue. **Does NOT automatically establish rival mechanism E2** (intrinsic superficial slow resonance / $I_h$ / deep bandpass narrowing), which requires its own direct positive test. |
| `INCONCLUSIVE` | 95% CIs span both `0` and `+0.06`, OR residual `V1 S_SST` mismatch in `R1` exceeds `±10%` of `A0`, OR `K1 - K0` FB current selectivity `< 5 dB` | Unresolved at `n = 3` or failed manipulation check; do not claim rescue or refutation. |

---

## 5. Authorization Status

**AUTHORIZED & SEALED (2026-12-17):** Sealed prior to GPU execution under `jaxfne 0.5.17` per owner standing authorization across LANSA / LANSA-SCZ / SCZ.

---

## 6. Observed 3-Seed GPU Results (`jaxfne 0.5.17`)

- **Receipt:** `results/lansa_divergence/lansa_p13_factorial_v1.json` (`fig_lansa_p13_factorial.png`, `jaxfne==0.5.17`, `envbind` digest `c0a211045f95`, GPU RTX A4000, `runtime_s = 1132.91 s`, `seeds = [1001, 1002, 1003]`).
- **Numerical & Parity Verification:** `f00_parity_err_vs_p12_a3 = 0.0` (bit-exact parity with `P12 A3_PhysDelay_Loop`), `max_theorem_p13_m1_closure_err = 1.39e-16`, `kirchhoff_err = 1.67e-16`, `external_theta_drive = 0.0`.
- **Frozen Decision Verdict:** **`INCONCLUSIVE`** (preserved verbatim under the pre-specified decision rule: `main_K` on `Delta_coh_S` had 95% CI `[-0.0544, +0.1542]` spanning zero, even though `main_K` on net $\Delta_{\theta-\alpha\beta}$ and $\Gamma$ were strictly positive).

### 6.1 Per-Arm 3-Seed Summary (`mean` across `[1001, 1002, 1003]`)

| Arm | `V1_S_E` (Hz) | `V1_S_SST` (Hz) | $\Delta_0$ | $\Delta_{\mathrm{coh},S}$ | $-\Delta_{\mathrm{coh},D}$ | Net $\Delta_{\theta-\alpha\beta}$ (± SEM) | $\Gamma$ | FB $\theta/\alpha\beta$ (dB) | `coh_th` | `r_gm40` | `ssim_100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F00_K0_R0` (`A3`) | `1.59` | `5.89` | `+0.0264` | `-0.1752` | `+0.1421` | `-0.0068 ± 0.0133` | `0.930` | `-4.06` | `0.434` | `0.298` | `0.322` |
| `F01_K0_R1` (`SST match`) | `1.74` | `4.06` | `+0.0128` | `-0.0749` | `+0.0652` | `+0.0031 ± 0.0812` | `1.005` | `-3.98` | `0.302` | `0.373` | `0.337` |
| `F10_K1_R0` (`NMDA100`) | `1.60` | `5.72` | `+0.0136` | `-0.0456` | `+0.1211` | `+0.0891 ± 0.0634` | `1.208` | `+5.75` | `0.278` | `0.411` | `0.352` |
| `F11_K1_R1` (`Both`) | `1.75` | `3.98` | `+0.0216` | `-0.1047` | `+0.0896` | `+0.0065 ± 0.0403` | `0.977` | `+3.97` | `0.235` | `0.306` | `0.326` |

### 6.2 Frozen Primary Factorial Contrasts (`n = 3`, `df = 2`, 95% $t$-CI)

| Contrast | `Delta_coh_S` (95% CI, $d_z$) | Net $\Delta_{\theta-\alpha\beta}$ (95% CI, $d_z$) | $\Gamma$ (95% CI, $d_z$) | FB $\theta/\alpha\beta$ dB (95% CI, $d_z$) |
|---|---|---|---|---|
| `main_K` (`NMDA100 - 50/50`) | `+0.0499 [-0.0544, +0.1542]` ($+1.19$) | **`+0.0496 [+0.0169, +0.0824]`** ($+3.77$) | **`+0.1252 [+0.0839, +0.1666]`** ($+7.53$) | **`+8.88 [+5.99, +11.77]`** ($+7.63$) |
| `main_R` (`R1 - R0`) | `+0.0206 [-0.1113, +0.1525]` ($+0.39$) | `-0.0364 [-0.1813, +0.1085]` ($-0.62$) | `-0.0779 [-0.3404, +0.1847]` ($-0.74$) | `-0.85 [-1.53, -0.16]` ($-3.07$) |
| `interaction_KxR` | `-0.1594 [-0.5328, +0.2139]` ($-1.06$) | `-0.0925 [-0.7632, +0.5782]` ($-0.34$) | `-0.3059 [-1.8573, +1.2455]` ($-0.49$) | `-1.86 [-5.86, +2.15]` ($-1.15$) |
| `F11_vs_F00` (`Joint`) | `+0.0705 [-0.1236, +0.2646]` ($+0.90$) | `+0.0133 [-0.1102, +0.1367]` ($+0.27$) | `+0.0473 [-0.1742, +0.2689]` ($+0.53$) | `+8.03 [+4.58, +11.48]` ($+5.78$) |

### 6.3 Empirical DC-Step Susceptibility vs. Firing-Rate Ratio (`s1001`, `+15 pA` probe) & Qualifications

- **`F00_K0_R0`:** Measured $\hat{\chi}_{D_E}/\hat{\chi}_{S_E} = 1.447$ (`31.41 / 21.71 Hz/nA`) vs. firing-rate ratio $\nu_{D_E}/\nu_{S_E} = 2.917$ (susceptibility ratio is **less than half** the firing-rate ratio).
- **`F11_K1_R1`:** Measured $\hat{\chi}_{D_E}/\hat{\chi}_{S_E} = 1.191$ (`28.09 / 23.59 Hz/nA`) vs. firing-rate ratio $\nu_{D_E}/\nu_{S_E} = 2.704$; `V1_S_SST` susceptibility drops from `23.06` (`F00`) to `12.58 Hz/nA` (`F11`).
- **Scientific Interpretation & Non-Automatic-Rival Qualification:** Switching interareal feedback kinetics from `50/50 AMPA+NMDA` to charge-conserving `100% NMDA 100ms` (`Factor K`) passed its manipulation check (`+8.88 dB` FB selectivity) and produced a statistically significant main effect on net $\Delta_{\theta-\alpha\beta}$ (`+0.0496 [+0.0169, +0.0824]`, $d_z = +3.77$) and $\Gamma$ (`+0.1252 [+0.0839, +0.1666]`, $d_z = +7.53$), with `F10_K1_R0` reaching $\Delta_{\theta-\alpha\beta} = +0.0891$ (near `PROTO = +0.1018`) by reducing $\Delta_{\mathrm{coh},S}$ from `-0.1752` to `-0.0456`. Because the frozen verdict requires `main_K` on $\Delta_{\mathrm{coh},S}$ to exclude zero across `n = 3` seeds (partially offset by `R1` interaction), the overall factorial verdict remains `INCONCLUSIVE`, and neither this outcome nor `main_R`'s null CI automatically establishes any rival mechanism.

# ANALYSIS_AGSDR_P5C_GDSS_RECEIPT_DISSECTION — Bounded Zero-Simulation GDSS Analysis

- **Date:** `2026-12-18`
- **Scope:** Zero-simulation analysis of existing sealed receipts only (`results/agsdr/agsdr_p5c_mechanistic_identification_v1.json` at `946888ae`, `results/agsdr/agsdr_p5b_endogenous_ei_v1.json` at `c1ccae5`, `results/agsdr/agsdr_p5_snn_benchmarks_v1.json`, `results/agsdr/agsdr_p4f_adaptive_compute_and_snn_v1.json`).
- **Status:** `AGSDR-P5c CLOSED` at `946888ae` (zero retuning, zero additional seeds, zero comparator substitution).

---

## 1. Does Realized $\alpha_t$ Track Useful Supervised/Auxiliary Gradient Alignment?

**No.** Across both tasks in `agsdr_p5c_mechanistic_identification_v1.json` (`n = 12` paired seeds `[7101..7112]`), the endogenous quadrature-phase controller (`M5-Endog-OpenLoop`) fails to align $\alpha_t$ with instantaneously informative gradients:

- **10% sparse LIF SNN:** `M5` exhibits **negative** gradient-difference covariance (`cov_alpha_diff = -0.00690`) and negative second-moment coupling (`cov_alpha2_diff2 = -0.01016`, `alpha_mean = 0.7204`, `alpha_std = 0.0871`, `alpha_lag1_autocorr = 0.5872`). Removing the covariance term completely (`M2-Constant-RealizedMean`, $\alpha \equiv 0.7204$, zero covariance) improves accuracy (`0.7094` vs `0.6928`, `M5 - M2 = -1.67 pp`, 95% CI `[-4.16, +0.82]`), and breaking instantaneous alignment while preserving autocorrelation (`M4-CircularShift-Endog`, `lag1 = 0.5797`) likewise improves accuracy (`0.7083` vs `0.6928`, `M5 - M4 = -1.56 pp`, 95% CI `[-3.73, +0.62]`).
- **Non-saturated Optax JIT MLP:** `M5` exhibits **positive** `cov_alpha_diff = +34.89` and `cov_alpha2_diff2 = +47.15` (`alpha_mean = 0.7658`, `alpha_std = 0.1714`, `alpha_skew = -1.0287`, `lag1 = 0.5297`), yet still trails `M2` (`0.7203` vs `0.7260`, `M5 - M2 = -0.57 pp`, 95% CI `[-1.65, +0.50]`). Mechanistically, because sensory gradient noise inflates $\|S_t\|^2$ during low-excitability phases, $\langle S_t, S_t - R_t \rangle$ co-varies with **noise variance** rather than clean signal-to-noise ratio, so positive `cov_alpha2_diff2 = +47.15` inflates $\mathbb{E}\|G_t\|^2$ (`346.4`) during noisy steps instead of attenuating noise.

---

## 2. DC ($\bar{\alpha}$) vs. Covariance ($\operatorname{Cov}(\alpha_t, S_t - R_t)$) Decomposition

Decomposing $\mathbb{E}[G_t] = \bar{\alpha}\,\mathbb{E}[S_t] + (1 - \bar{\alpha})\,\mathbb{E}[R_t] + \operatorname{Cov}(\alpha_t, S_t - R_t)$ across the constant-$\alpha$ ladder (`M1`, `M2`, `M0b`, `M0a`) vs. oscillatory `M5`:

| Arm (Constant DC Ladder + `M5`) | SNN $\bar{\alpha}$ | SNN Acc. | SNN AUAC | MLP $\bar{\alpha}$ | MLP Acc. | MLP AUAC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1-Constant-Nominal` | `0.650` | `0.6992` | `0.6128` | `0.650` | **`0.7354`** | **`0.6694`** |
| `M2-Constant-RealizedMean` (*ex post*) | `0.720` | `0.7094` | `0.6611` | `0.766` | `0.7260` | `0.6574` |
| `M0b-Static-GSDR-0.90` | `0.900` | `0.7228` | `0.7276` | `0.900` | `0.7219` | `0.6482` |
| `M0a-Supervised-AdamW` | `1.000` | **`0.7356`** | **`0.7365`** | `1.000` | `0.7156` | `0.6408` |
| `M5-Endog-OpenLoop` (`M2` + osc. cov) | `0.720` | `0.6928` (`-1.67 pp` vs `M2`) | `0.6770` | `0.766` | `0.7203` (`-0.57 pp` vs `M2`) | `0.6508` |

- **DC dominance & opposite task optima:** Static $\bar{\alpha}$ drives a monotone **upward** curve on sparse LIF SNN (`0.650 -> 1.000`: `+3.64 pp` accuracy, `+12.37 pp` AUAC) and a monotone **downward** curve on noisy Optax MLP (`0.650 -> 1.000`: `-1.98 pp` accuracy, `-2.86 pp` AUAC).
- **Oscillatory covariance contribution:** Adding endogenous oscillatory covariance on top of `M2` (`M5 - M2`) is **negative** on both tasks (`-1.67 pp` SNN, `-0.57 pp` MLP). Moreover, `M5`'s quadrature controller remains stuck near $\bar{\alpha} \approx 0.72\text{–}0.77$ on both tasks, failing to move toward either task's optimal DC operating point.

---

## 3. Endogenous Feedback Signal Information (`M6` vs. `M7-ClosedLoop-Replay`)

- **`Nominal` (`M6 - M5`) & `P2` Noise Burst (`M6 - M7`):** Null/negative on both tasks (`SNN P2: -0.14 pp [-2.62, +2.34], p_holm = 0.904`; `MLP P2: -1.56 pp [-3.66, +0.54], p_holm = 0.518`; `SNN Nom: +1.00 pp, p_holm = 0.240`; `MLP Nom: -0.89 pp, p_holm = 0.819`). Live feedback provides no measurable benefit under stationary or noise-burst regimes.
- **`P1` Phase Jump ($+\pi/2$ at $t = 90$):** Both tasks show positive point estimates for live `M6` over open-loop replay `M7` (`MLP: +1.15 pp [+0.29, +2.01], p = 0.0137, p_holm = 0.0684`; `SNN: +3.39 pp [-0.03, +6.80], p = 0.0515, p_holm = 0.1546`), accompanied by measurable live AdEx phase sensitivity (`14.83` MLP, `97.32` SNN) and PLV shifts (`0.490 -> 0.421` MLP, `0.490 -> 0.520` SNN). However, **neither** survives Holm–Bonferroni ($\alpha = 0.05$) or meaningful-effect thresholds, and any perturbation-tracking signal is obtained at `+105%` to `+301%` total wall-time overhead rather than $O(1)$ direct state sensing.

---

## 4. Protocol-Level Inconclusiveness vs. Nominal Exclusion of Meaningful Positive Effects

- **Why protocol verdict is `INCONCLUSIVE`:** Under frozen §4.3, TOST equivalence requires the entire 90% CI to lie inside $[-\Delta_{\mathrm{eq}}, +\Delta_{\mathrm{eq}}]$. Because the 90% CI lower bounds extend past $-\Delta_{\mathrm{eq}}$ on the **harmful (negative)** side (`SNN M5-M2: [-3.70, +0.37]` vs `±1.50 pp`; `SNN M5-M4: [-3.33, +0.22]` vs `±1.50 pp`; `MLP M5-M2: [-1.45, +0.31]` vs `±1.00 pp`), practical equivalence is not established.
- **What nominal 95% confidence bounds already exclude:** On LIF SNN, **both** co-primary 95% CI upper bounds lie strictly below `+\delta_min = +2.0 pp` (`M5 - M2`: `+0.82 pp < +2.0 pp`; `M5 - M4`: `+0.62 pp < +2.0 pp`). On Optax MLP, `M5 - M2`'s 95% CI upper bound (`+0.50 pp`) lies strictly below `+\delta_min = +1.5 pp` (blocking co-primary IUT meaningful superiority even though `M5 - M4` upper bound is `+1.97 pp`). Thus, while protocol-level TOST remains `INCONCLUSIVE` between neutral and mildly harmful, **meaningful positive mechanistic superiority is already excluded at nominal 95% confidence on SNN (both contrasts) and on MLP DC-controlled contrast**.

---

## 5. Static-Baseline Harm & Measured Total-Cost Overhead

- **Statistically significant static-baseline harm (LIF SNN, Family B Holm–Bonferroni):** `M5-Endog-OpenLoop` (`0.6928`) underperforms `M0a-Supervised-AdamW` (`0.7356`) by **`-4.28 pp`** (95% CI `[-6.83, -1.72]`, $p_{\mathrm{Holm}} = 0.0180$) and `M0b-Static-GSDR-0.90` (`0.7228`) by **`-3.00 pp`** (95% CI `[-5.11, -0.89]`, $p_{\mathrm{Holm}} = 0.0382$). On Optax MLP, `M5` (`0.7203`) is indistinguishable from `M0a` (`0.7156`, $p_{\mathrm{Holm}} = 0.925$) and `M0b` (`0.7219`, $p_{\mathrm{Holm}} = 0.925$).
- **Measured total-cost overhead (`jaxfne==0.5.17` AdEx included):**
  - **LIF SNN:** `M0a` `0.219 s` (`3.36 acc/s`) vs `M5` `0.484 s` (`+121.4%`, `38.3%` AdEx, `1.43 acc/s`, `2.35×` worse throughput) vs `M6` `0.878 s` (`+301.2%`, `84.7%` live AdEx, `0.80 acc/s`, `4.20×` worse throughput).
  - **Optax MLP:** `M0a` `0.498 s` (`1.44 acc/s`) vs `M5` `0.836 s` (`+67.7%`, `22.2%` AdEx, `0.86 acc/s`) vs `M6` `1.022 s` (`+105.0%`, `45.4%` live AdEx, `0.70 acc/s`).

**Conclusion:** Endogenous oscillatory mixing should **not** be expanded further until a minimal nonoscillatory state-dependent mixing reference (`docs/programme/SPEC_AGSDR_P5D_STATE_DEPENDENT_REFERENCE.md`) is benchmarked as a matched baseline.

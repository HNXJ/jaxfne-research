# Note: Analytical Decomposition of `U_Joint_Rep3_FastSTD` Superlinear Amplification (`FUTURE-GLO-NONLINEAR-JOINT-AMP`)

**Status:** `ZERO_SIM_ANALYTICAL_FINDING` (read-only analysis of existing sealed Block 10 receipt `results/fixation_boat/fixation_glo_block10_predictions_confirm_v1.json`; frozen `2f8b1ac9` manuscript untouched).  
**Date:** 2026-12-23  
**Seeds:** `PRED_CONF_SEEDS_8 = [2035..2042]` (retired; zero new runs executed).

---

## 1. Key Finding: 78.7% True `ΔP4` Burst, Not `ΔP3` Subtraction Artifact

Using the exact identity $\mathrm{GO} = \Delta P_4 - \Delta P_3$ on the `2 × 2` `(N_rep ∈ {4, 3}) × (τ_STD ∈ {0.65, 0.35 s})` sub-design relative to `Nominal`:

| Observable | `Nominal` | `Δ(Rep3)` | `Δ(FastSTD)` | Additive Pred. | Observed `Joint` | **Interaction** | Share of `PFC GO` Int. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cos(h_pen, h_fin)` | `+0.676` | `-0.240` | `-0.444` | `-0.008` | `+0.173` | **`+0.180`** *(sub-additive)* | — |
| **`PFC GO` (Hz)** | `+2.222` | `+1.309` | `+1.013` | `+4.543` | **`+7.367`** | **`+2.824`** | `100.0%` |
| `ΔP4` (Hz) | `+2.667` | `+0.117` | `-0.211` | `+2.573` | **`+4.797`** | **`+2.223`** | **`78.7%`** |
| `ΔP3` (Hz) | `+0.445` | `-1.191` | `-1.224` | `-1.970` | `-2.570` | `-0.601` (`-ΔP3: +0.601`) | `21.3%` |
| `PFC_tgt ΔP4` (Hz) | `+21.518` | `+1.253` | `-1.049` | `+21.722` | **`+40.295`** | **`+18.573`** | *(headroom risk `> 30 Hz`)* |

- **Interpretation:** Individually, `P_B_Rep3` lowers `cos` (`0.676 → 0.436`) while encountering nominal `x_std` attenuation (`ΔP4 = +0.117 Hz`), and `P_D_FastSTD` restores `x_std` (`V1 LO → +0.01 Hz`) while encountering longer-train cascade saturation (`ΔP4 = -0.211 Hz`). Combined, **unsaturated `h_fin` separation × full `x_std` throughput** yields a superlinear multiplicative `ΔP4` surge (`+18.57 Hz` interaction on `PFC_tgt`).

## 2. Closed-Form Scalar `cos(h_pen, h_fin)` Predictors Fail on `Joint`

All candidate 1D functions of `cos` fitted strictly to Part I (`9` conditions) and evaluated OOS on Part II (`3` unseen conditions):

| Model (fit Part I only) | Equation | Train RMSE (Hz) | OOS RMSE (Hz) | `Joint` Obs / Pred (Err) |
| --- | --- | ---: | ---: | ---: |
| `M1_Linear_cos` | `5.061 - 5.004 cos` | `0.381` | `2.014` | `7.37 / 4.20 (+3.17)` |
| `M2_Quad0_d2` | `7.706 (1 - cos)^2` | `0.888` | `1.848` | `7.37 / 5.27 (+2.09)` |
| `M3_Quad_d2` | `0.821 + 5.494 (1 - cos)^2` | `0.625` | `1.914` | `7.37 / 4.58 (+2.79)` |
| `M4_Power_d` | `6.884 (1 - cos)^1.296` | `0.602` | **`1.427`** | `7.37 / 5.38 (+1.98)` |
| `M5_Exp_d` | `0.269 exp(4.285 (1 - cos))` | `1.426` | `1.646` | `7.37 / 9.32 (-1.95)` |
| `M6_LinQuad0_d` | `6.709 d - 2.744 d^2` | `0.322` | `2.253` | `7.37 / 3.67 (+3.69)` |

Because `cos` itself moves *sub-additively* (`+0.180`), no monotonic 1D curve in `cos(h_pen, h_fin)` can reconcile the Part I surface with the `Joint` `ΔP4` burst — establishing **explicit two-variable coupling (`x_std` throughput × `h_fin` separation)** as the required minimal model class for any future post-freeze theory extension.

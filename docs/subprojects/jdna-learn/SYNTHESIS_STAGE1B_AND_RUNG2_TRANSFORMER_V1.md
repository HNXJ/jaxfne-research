# `jdna-learn` Stage 1B & Stage 2 Synthesis — Rung 1 v2 & Frozen 4-Layer JAX Transformer

- **Receipts (all additive, `v1` untouched):**
  - Stage 1A Rung 1 v1 (preserved): [`results/jdna_learn_stage1_rung1_v1.json`](../../../results/jdna_learn_stage1_rung1_v1.json)
  - Stage 1B Rung 1 v2 (MLP `M1`): [`results/jdna_learn_stage1b_rung1_v2.json`](../../../results/jdna_learn_stage1b_rung1_v2.json) (`elapsed_s = 11.05 s`)
  - Stage 2 Rung 2 (Frozen 4-Layer Causal JAX Transformer `F`): [`results/jdna_learn_stage2_rung2_transformer_v1.json`](../../../results/jdna_learn_stage2_rung2_transformer_v1.json) (`elapsed_s = 11.95 s`)
- **Seeds:** `JDNA_LEARN_DEV_SEEDS_8 = [12018..12025]` (`conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`)
- **Execution authority:** `jaxfne == 0.5.19` (`jdna_learn_cascade_v1`), exact `n_substeps = 20` (1 full 20 ms cycle)

---

## 1. Stage 1B Mechanistic Upgrade Flowchart

```mermaid
flowchart LR
    X["Host Input / Tap (X_t)"] --> H3["Fast Ionic Homeostasis H_i (fast_homeo_alpha = 0.55)"]
    H3 -->|"Tracks 4x shock"| PR["Predictive Routing Residual (x_scaled - x_pred)"]
    PR -->|"Surprise s_t vs thresh 0.18"| SIL["Predictive Silence Gate (write_rate 1.000 -> 0.476 (R1v2) / 0.265 (R2))"]
    SIL -->|"Zero backprop"| DW["Matched-Step Causal Hebbian / Delta Update (dw_t)"]
    DW -->|"Stability gate: (1 - 1.4*err_norm)"| ZS["Slow Anchor z_slow (protected during rule shifts)"]
    DW -->|"Local align = cos(dw_t, z_slow)"| RG["Reinstatement Gain g_slow in [0, 1]"]
    RG --> OUT["w_eff = w_fast + g_slow * z_slow"]
    ZS --> OUT
```

## 2. Rung 2 Two-Tap & All-Layer Unsupervised Hebbian Attention (Frozen 4-Layer Transformer `F`)

```mermaid
flowchart TD
    T["Causal Token Window (len <= W=16, T=320)"] --> L0["Frozen Layer 0 (Pre-LN + MHA + GELU)"]
    L0 --> L1["Frozen Layer 1 -> Early Tap h_1"]
    L1 -->|"Area 1 input (strictly <= t)"| CTX["JDNA Cortical HDP Node (4-timescale cascade + H_i)"]
    L1 --> L2["Frozen Layer 2"]
    L2 --> L3["Frozen Layer 3 -> Late Tap h_3 / Logits"]
    CTX -->|"Two-tap residual OR all-4-layer gain (rho(Gamma) = 0.302 < 1)"| L3
    L3 --> SC["Score logits_t vs target y_t (BEFORE observing y_t)"]
    SC -->|"Observe y_t ONLY after scoring"| ERR["Local 3rd-Factor Error (onehot(y_t) - softmax(logits_t))"]
    ERR -->|"Update s_{t+1} (zero backprop through F)"| CTX
```

---

## 3. Core Stage 1B & Rung 2 Equations

1. **Fast Ionic Homeostasis (`H_i`):**
   $$h_{\text{norm},t} = (1 - \alpha_H)\, h_{\text{norm},t-1} + \alpha_H \sqrt{\tfrac{1}{d}\sum_i x_{t,i}^2}, \qquad x_{\text{scaled},t} = \frac{x_t}{\max(h_{\text{norm},t},\, 0.35)}$$
   with $\alpha_H = 0.55$ in Stage 1B / Rung 2.

2. **Noise-Floor-Calibrated Predictive Silence Gate:**
   $$g_{\text{write},t} = \sigma\!\big(s_{\text{pr}}\cdot(\text{surprise}_t - \theta_{\text{pr}})\big), \qquad \theta_{\text{pr}} = 0.18\text{ (Rung 1 v2)},\; 0.22\text{ (Rung 2)}$$

3. **Stability-Gated Consolidation & Local Alignment-Gated Reinstatement (zero labels / zero oracle):**
   $$s_{\text{stab}} = \operatorname{clip}(1 - 1.4\,\|e_t\|_{\text{tanh}},\, 0,\, 1)$$
   $$a_t = \frac{\langle \Delta w_t,\, z_{\text{slow},t-1} \rangle}{\|\Delta w_t\|_2 \|z_{\text{slow},t-1}\|_2 + \varepsilon}, \qquad g_{\text{slow},t} = 0.70\, g_{\text{slow},t-1} + 0.30\,\sigma\!\big(5(a_t - 0.02)\big)$$

4. **Theorem 1 — Frozen 4-Layer Transformer (`rung2_transformer.py`):**
   - Exact zero-init identity ($\alpha_l = 0$): `max_abs_diff = 0.0`, `exact_identity = 1.0`.
   - Series all-4-layer spectral radius ($\alpha_l = [0.08, 0.08, 0.08, 0.08]$): **`rho(Gamma) = 0.3019 < 1`** (`is_iss_stable = true`).

---

## 4. Exact 8-Seed Results — Stage 1B Rung 1 v2 (Frozen 3-Layer MLP `M1`)

Exact rate match: `N_ctx_subset.mean_sp_in = 0.2385` vs `N_ctx_no_osc.mean_sp_in = 0.2386` (`|Δ| = 0.00011`). Tuned `B2_deltanet`: `eta = 0.60, lam = 0.95`.

| Arm | Overall MSE | Shock Onset (`shk15`) | Shock All (`P3`) | Revisit A (`rev15`) | Write Rate (`P4` pred) | Write Rate (`P4` burst) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_frozen_M1` | `0.3852` | `0.3828` | `0.3774` | `0.3788` | `0.000` | `0.000` |
| `B1_static_adapter` | `1.5508` | `6.2849` | `5.9880` | `0.0403` | `0.000` | `0.000` |
| `B2_deltanet` | `0.1220` | `0.2808` | `0.1266` | `0.2378` | `1.000` | `1.000` |
| **`B3_rate_PR_cortex`** | **`0.1140`** | **`0.1615`** | **`0.0947`** | `0.2545` | **`0.361`** | `0.988` |
| `N_ctx_subset` | `0.1309` | `0.1796` | `0.1150` | `0.2611` | `0.476` | `0.985` |
| `N_ctx_allparam` | `0.1309` | `0.1796` | `0.1150` | `0.2611` | `0.476` | `0.985` |
| `N_ctx_no_osc` | `0.1319` | `0.1759` | `0.1140` | `0.2623` | `0.472` | `0.986` |
| `N_ctx_no_H` | `0.1291` | `0.1684` | `0.0795` | `0.2610` | `0.498` | `0.988` |
| `N_ctx_no_cascade` | `0.1483` | `0.1780` | `0.1485` | `0.2439` | `0.558` | `0.989` |
| `N_ctx_no_PR` | `0.1260` | `0.1829` | `0.1107` | `0.2634` | `1.000` | `1.000` |

**Key paired sign-flip contrasts (`n = 8`):**
- `N_ctx_subset - B0` (overall MSE): **`-0.2543`** (`[-0.2744, -0.2342]`, `p = 0.0078`) — 66% MSE drop.
- `N_ctx_subset - no_PR` (`write_rate_p4_pred`): **`-0.5244`** (`[-0.5603, -0.4885]`, `p = 0.0078`) — cuts predictable-stretch writes by more than half while bursts stay at `0.985`.
- `N_ctx_subset - no_osc` (`stdp_coinc`): **`+0.00205`** (`[+0.00156, +0.00253]`, `p = 0.0078`) & overall MSE **`-0.00097`** (`p = 0.0156`).
- **Honest negatives preserved:** `N_ctx_subset` trails `B2` slightly (`+0.0089`, `p = 0.0078`) and `B3` (`+0.0169`, `p = 0.0078`), and trails `B2` on `rev15` (`+0.0233`, `p = 0.0156`); `no_H shk15` contrast is null (`p = 0.6562`); `B3_rate_PR_cortex` beats `B2` overall (`0.1140` vs `0.1220`).

---

## 5. Exact 8-Seed Results — Stage 2 Rung 2 (Frozen 4-Layer Causal JAX Transformer `F`)

Exact rate match: `N_ctx_twotap.mean_sp_in = 0.2086` vs `N_ctx_no_osc.mean_sp_in = 0.2079` (`|Δ| = 0.00070`). Tuned `B2_deltanet`: `eta = 3.0, lam = 0.94`.

| Arm | Overall Acc | Overall CE | B1 (`pi_A`) | B2 (`pi_B`) | B3 (`shock+odd`) | B4 (`rev20`) | Write Rate (`B3` pred) | Write Rate (`B3` oddball) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_frozen_F` | `0.036` | `2.848` | `0.047` | `0.034` | `0.006` | `0.050` | `0.000` | `0.000` |
| `B1_static_adapter` | `0.499` | `2.383` | `0.986` | `0.067` | `0.008` | `0.906` | `0.000` | `0.000` |
| `B2_deltanet` | `0.568` | **`1.616`** | `0.486` | `0.425` | `0.909` | **`0.350`** | `1.000` | `1.000` |
| **`B3_rate_PR`** | **`0.582`** | `1.796` | **`0.500`** | **`0.431`** | **`0.922`** | `0.275` | **`0.192`** | `0.667` |
| `N_ctx_twotap` | `0.496` | `2.060` | `0.380` | `0.317` | `0.911` | `0.206` | `0.265` | `0.669` |
| `N_ctx_alllayer` | `0.496` | `2.061` | `0.383` | `0.319` | `0.911` | `0.194` | `0.265` | `0.669` |
| `N_ctx_no_osc` | `0.501` | `2.055` | `0.392` | `0.327` | `0.909` | `0.200` | `0.265` | `0.669` |
| `N_ctx_no_H` | `0.457` | `2.120` | `0.320` | `0.261` | `0.917` | `0.181` | `0.262` | `0.559` |
| `N_ctx_no_cascade` | `0.471` | `2.148` | `0.359` | `0.287` | `0.892` | `0.225` | `0.320` | `0.670` |
| `N_ctx_no_PR` | `0.560` | `1.793` | `0.486` | `0.400` | `0.919` | `0.238` | `1.000` | `1.000` |

**Key paired sign-flip contrasts (`n = 8`):**
- `N_ctx_twotap - B0` (overall acc): **`+0.4602`** (`[+0.4196, +0.5007]`, `p = 0.0078`) & CE **`-0.7879`** (`p = 0.0078`).
- `N_ctx_twotap - no_PR` (`write_rate_b3_pred`): **`-0.7348`** (`[-0.7430, -0.7267]`, `p = 0.0078`) — **`3.8×` fewer writes** on predictable runs (`0.265` vs `1.000`).
- **Honest scientific boundary (non-circular falsifier worked!):**
  - On Rung 2, `N_ctx_twotap - no_osc` gave **`stdp_coinc = -0.00193`** (`p = 0.0078`) and **`acc = -0.0051`** (`p = 0.2969`, n.s.) — fixed `cos(2π t/20)` input phase aligned well in Rung 1 (`+0.0021`) but slightly misaligned with the E-population phase in Rung 2, proving our non-circular STDP test genuinely can fail.
  - `N_ctx_twotap` trails `B2` (`-0.0727`, `p = 0.0078`) and `B3` (`-0.0859`, `p = 0.0078`) on accuracy; **`B3_rate_PR`** (rate-only Predictive Routing cortex) **beats `B2_deltanet` on overall accuracy (`58.2%` vs `56.8%`) at `5.2×` fewer writes (`0.192` vs `1.000`)**, while `B2` retains lower overall CE (`1.616` vs `1.796`) and higher `rev20` (`0.350` vs `0.275`).
  - `N_ctx_alllayer - twotap` = `+0.0000` (`p = 1.0000`) under conservative `alpha_l = 0.08`.

---

## 6. Next High-Value Direction
1. **Adaptive phase locking (closes Rung 2 `no_osc` inversion):** instead of a fixed open-loop `cos(2π t/20)` input phase, gate input spike timing by the *endogenous* local PV/E oscillation phase (true Communication-Through-Coherence / CTC).
2. **Rung 3 (Embodied Shifting-Physics Game)** using the winning **`B3_rate_PR` / CTC-locked `N_ctx`** architecture on a delayed unstable plant.

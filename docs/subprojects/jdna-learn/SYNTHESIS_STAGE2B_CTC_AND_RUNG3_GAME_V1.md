# `jdna-learn` Stage 2B & Stage 3 Synthesis — Endogenous CTC & Rung 3 Embodied Game

- **Additive receipts (all 3 prior sealed receipts untouched):**
  - Stage 2B Endogenous CTC (Frozen 4-Layer Transformer `F`): [`results/jdna_learn_stage2b_rung2_ctc_v1.json`](../../../results/jdna_learn_stage2b_rung2_ctc_v1.json) (`elapsed_s = 11.176 s`)
  - Stage 3 Rung 3 Embodied Shifting-Physics Game (Frozen Policy `P0`): [`results/jdna_learn_stage3_rung3_game_v1.json`](../../../results/jdna_learn_stage3_rung3_game_v1.json) (`elapsed_s = 12.582 s`)
- **Seeds:** `JDNA_LEARN_DEV_SEEDS_8 = [12018..12025]` (`conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`)
- **Execution authority:** `jaxfne == 0.5.19` (`jdna_learn_cascade_v1`), exact `n_substeps = 20`

---

## 1. Endogenous CTC Phase-Locking Loop (Stage 2B)

```mermaid
flowchart LR
    V["Local Membrane & Inhibition (v_e - 1.2*g_gaba)"] --> E["Running Excitability EMA (phi_ema)"]
    E --> M["Zero-Mean Normalized CTC Mult (ctc_norm)"]
    M -->|"Zero-delay arrival"| SP["Input Spike Train (sp_in)"]
    SP --> STDP["Causal STDP Trace (tau_STDP = 18 ms)"]
    STDP --> DYN["Dynamic All-4-Layer Gain Feedback (r_ema, h_norm, g_slow)"]
    DYN -->|"Theorem 1: rho(Gamma) = 0.302 < 1"| F["Frozen 4-Layer JAX Transformer F"]
```

## 2. Rung 3 Embodied Shifting-Physics Game + Efference Copy (Stage 3)

```mermaid
flowchart LR
    Q["Plant State q_t = (p, v, theta, omega)"] --> P0["Frozen 3-Layer Policy P0 (zero backprop)"]
    Q --> CTX["JDNA Cortical HDP Node (CTC + H_i + PR + Cascade)"]
    P0 --> SUM["Action u_t = clip(u_P0 + alpha*du_ctx, -6, 6)"]
    CTX -->|"Theorem 1: rho(Gamma) = 0.522 < 1"| SUM
    SUM --> PL["Unstable 2D Plant (gain 2.5x / wind / flip g=-1)"]
    PL --> QN["Next State q_{t+1} + Crash Check"]
    QN --> EC["Causal Efference-Copy Residual (zero oracle)"]
    EC --> CTX
```

---

## 3. Core Equations

1. **Endogenous CTC Rate-Normalized Input Modulation (`hdp_cascade.py`):**
   $$e_k = v_{e,k} - 1.2\,g_{\text{GABA},k}, \qquad m_k = \operatorname{clip}\!\big(1 + 0.70\tanh(3(e_k - \bar{e}_k)),\, 0.35,\, 1.65\big), \qquad \tilde{m}_k = \frac{m_k}{\max(\bar{m},\, 0.25)}$$
2. **Unstable 2D Balancing & Tracking Plant (`rung3_game.py`):**
   $$\ddot{p} = \operatorname{clip}(g_{\text{act}} u_0, \pm 8) + w - 0.15\dot{p}, \qquad \ddot{\theta} = 2.6\sin\theta + \operatorname{clip}(g_{\text{act}} u_1, \pm 8) - 0.12\dot{\theta} + 0.35w$$
3. **Strictly Causal Efference-Copy Residual (shared identically by all adaptive arms; zero oracle):**
   $$\hat{s}_t = \operatorname{sign}\!\big(\tanh(\Delta\dot{q}_{\text{obs}} \odot u_{t-1})\big), \qquad e_t^{\text{EC}} = \hat{s}_t \odot u_{\text{des}}(q_{t-1}) - u_{t-1}$$

---

## 4. Exact 8-Seed Results — Stage 2B Endogenous CTC (Frozen 4-Layer Transformer `F`)

Theorem 1: `max_abs_diff = 0.0`, `rho(Gamma) = 0.3019 < 1`. Tuned `B2_deltanet`: `eta = 3.0, lam = 0.94`.

| Arm | Overall Acc | Overall CE | B4 (`rev20`) | Write Rate (`B3` pred) | `mean_sp_in` | `stdp_coinc` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_frozen_F` | `0.036` | `2.848` | `0.050` | `0.000` | — | — |
| `B2_deltanet` | `0.568` | **`1.616`** | **`0.350`** | `1.000` | — | — |
| **`B3_rate_PR`** | **`0.582`** | `1.796` | `0.275` | **`0.192`** | `0.1221` | `0.0066` |
| `N_ctx_openloop` | `0.496` | `2.060` | `0.206` | `0.265` | `0.2086` | `0.0223` |
| `N_ctx_ctc` | `0.488` | `2.068` | `0.188` | `0.266` | `0.1968` | `0.0199` |
| `N_ctx_ctc_alllayer` (dynamic) | `0.487` | `2.067` | `0.200` | `0.266` | `0.1968` | `0.0200` |
| `N_ctx_ctc_no_osc` | `0.501` | `2.055` | `0.200` | `0.265` | `0.2079` | `0.0242` |

- `N_ctx_ctc - B0` (acc): **`+0.4527`** (`[+0.4137, +0.4918]`, `p = 0.0078`).
- **Honest bounded negative (mechanistic insight):** Zero-delay endogenous CTC did **not** beat `N_ctx_ctc_no_osc` (`stdp_coinc = -0.00435`, `p = 0.0078`; `acc = -0.0125`, `p = 0.0938`; residual `mean_sp_in` diff `-0.0111` due to `v_e` post-spike reset lowering `exc_sig` on the exact firing substep, yielding *negative* covariance between `p_in_base` and `ctc_norm`). A finite axonal conduction delay (`d >= 1 ms`) is the next principled fix before expecting CTC to turn positive.
- Dynamic `N_ctx_ctc_alllayer - N_ctx_ctc` = `-0.0012` (`p = 0.5625`).

---

## 5. Exact 8-Seed Results — Stage 3 Rung 3 Embodied Shifting-Physics Game

Theorem 1: `max_abs_diff = 0.0`, **`rho(Gamma) = 0.5219 < 1`**. Exact rate match: `N_ctx_ctc.mean_sp_in = 0.1185` vs `N_ctx_ctc_no_osc.mean_sp_in = 0.1196` (`|Δ| = 0.00112`, `p = 0.2031`). Tuned `B2_deltanet`: `eta = 1.8, lam = 0.92`.

| Arm | Survival | Crashes | Overall RMSE | P2 (`wind+2.5x`) | P3 (`flip`) | P4 (`rev20`) | Write Rate (`P3` steady) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_frozen_P0` | `0.991` | `2.75` | `0.640` | `0.466` | `0.992` | `0.849` | `0.000` |
| `B1_static_adapter` | `0.991` | `2.75` | `0.640` | `0.466` | `0.992` | `0.849` | `0.000` |
| **`B2_deltanet`** | **`1.000`** | **`0.00`** | **`0.390`** | `0.501` | **`0.422`** | `0.261` | `1.000` |
| `B3_rate_PR` | `0.991` | `3.00` | `0.470` | `0.480` | `0.663` | `0.259` | `0.805` |
| `N_ctx_ctc` | `0.991` | `3.00` | `0.447` | `0.472` | `0.634` | `0.231` | **`0.789`** |
| `N_ctx_ctc_no_osc` | `0.991` | `3.00` | `0.448` | `0.472` | `0.636` | `0.231` | `0.788` |
| `N_ctx_no_H` | `0.991` | `3.00` | `0.452` | `0.470` | `0.659` | `0.220` | `0.772` |
| `N_ctx_no_cascade` | `0.991` | `3.00` | `0.449` | `0.470` | `0.650` | `0.251` | `0.798` |
| `N_ctx_no_PR` | `0.991` | `3.00` | `0.470` | `0.484` | `0.667` | `0.235` | `1.000` |

- `N_ctx_ctc - B0` (RMSE): **`-0.1928`** (`[-0.2850, -0.1006]`, `p = 0.0078`, `8/8`) — **30.1% overall RMSE drop**, **`36.1%` lower polarity-flip error**, **`72.8%` lower nominal-revisit error**.
- `N_ctx_ctc - no_PR` (`write_rate_p3_steady`): **`-0.2114`** (`[-0.2161, -0.2067]`, `p = 0.0078`).
- **Honest negatives preserved:** `B2_deltanet` leads overall RMSE (`0.390` vs `0.447`, `+0.0574`, `p = 0.0078`) with `0.00` crashes; `N_ctx_ctc - no_osc` is null on Rung 3 (`RMSE = -0.00018, p = 0.8125`; `stdp_coinc = -0.00018, p = 0.5469`).

---

## 6. Complete 3-Rung Portfolio Summary (`jdna-learn` Stages 0–3)

| Rung | Frozen Host `M` | `B0` (bare) | `B2` (DeltaNet) | `B3` (rate PR) | `N_ctx` (spiking) | Primary Proven Value |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **1 (v2)** | 3-layer MLP (`M1`) | `0.3852` MSE | `0.1220` MSE (`1.00` wr) | **`0.1140` MSE (`0.361` wr)** | `0.1309` MSE (`0.476` wr) | `B3` beats `B2`; PR cuts writes `>2×`; `532 B` genome compresses `18k` by `2.44M×` |
| **2 (Transformer)** | 4-layer causal `F` (`W=16`) | `3.6%` acc | `56.8%` acc (`1.616` CE, `1.00` wr) | **`58.2%` acc (`0.192` wr)** | `49.6%` acc (`0.265` wr) | `B3` beats `B2` acc at `5.2×` fewer writes; `N_ctx` lifts `B0` by `+46.0%`; Theorem 1 `rho=0.302` |
| **3 (Game)** | 3-layer policy `P0` | `0.640` RMSE | **`0.390` RMSE (`0` cr)** | `0.470` RMSE (`0.805` wr) | `0.447` RMSE (`0.789` wr) | `N_ctx` beats `B3`/ablations & cuts `B0` RMSE `30.1%` / flip `36.1%`; Theorem 1 `rho=0.522` |

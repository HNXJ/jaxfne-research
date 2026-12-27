# `jdna-learn` Stage 1A — Rung 1 Synthesis: Equations, Flowcharts & First 8-Seed Benchmark

- **Receipt:** [`results/jdna_learn_stage1_rung1_v1.json`](../../../results/jdna_learn_stage1_rung1_v1.json) (`git_sha = 1f124850`, `jaxfne == 0.5.19`, `elapsed_s = 12.50 s`, `n_substeps = 20` exact 1-cycle period)
- **Seeds:** `JDNA_LEARN_DEV_SEEDS_8 = [12018..12025]` (`conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`)
- **Code:** [`jomission/jdna_learn/`](../../../jomission/jdna_learn/) (`codec.py`, `hdp_cascade.py`, `coupling.py`, `rung1_benchmark.py`)
- **Native HDP Rule:** `jdna_learn_cascade_v1` registered on `jaxfne.hdp_rule` (`h_shape = (4,)`, `aux_layout = "per_neuron"`)
- **Status:** Stage 1A baseline executed cleanly (`5/5` unit/theorem tests PASS). **Honest negative/diagnostic findings preserved verbatim below** (including `B2` DeltaNet leading overall MSE due to a ~7.5× step-size mismatch in v1 prototype).

---

## 1. End-to-End "Decompress and Fit" Architecture Flowchart

```mermaid
flowchart LR
    G["Compact JDNA Genome (530-532 B)"] -->|"On-the-fly 4-factor decode"| S["Cortical Scaffold JDNA(A, L, N)"]
    X["Host Input / Layer Tap (X_t)"] --> H3["Level 3: Ionic Homeostasis (H_i)"]
    H3 --> PR["Predictive Routing Residual (x - x_pred)"]
    PR -->|"Unpredicted drive"| C["E-PV Gamma (~45 Hz) + L5/6-SST Alpha/Beta (~16 Hz)"]
    C -->|"Real spike traces (tau_STDP = 18 ms)"| H2["Level 2: Causal Hebbian / Delta Update"]
    H3 --> H1["Level 1: STP/STD Vesicle Depletion (x)"]
    H1 --> H2
    E["3rd-Factor Local Error (y_t - y_hat_t)"] -->|"Surprise gate (no backprop through M)"| H2
    H2 --> H4["Level 4: Benna-Fusi Cascade (w_fast <-> z_mid <-> z_slow)"]
    H4 -->|"Zero-init alpha_l envelope"| M["Frozen Host Model M (subset or all layers)"]
    M --> Y["Augmented Output (y_hat_t)"]
```

## 2. Laminar Predictive Routing & 4-Timescale HDP Loop

```mermaid
flowchart TD
    IN["Area 1 Input (x_scaled)"] --> SUB["Subtract Top-Down Prediction (x_pred)"]
    SUB -->|"Surprise s_t"| EXC["L4 / L2/3 Excitatory (E)"]
    EXC -->|"AMPA (5 ms)"| PV["PV Interneurons (fast shunting GABA_A, 6 ms)"]
    PV -->|"Gamma feedback inhibition"| EXC
    EXC -->|"NMDA (80 ms)"| SST["L5/6 -> SST Interneurons (GABA_B, 35 ms)"]
    SST -->|"Slow alpha/beta cancellation"| EXC
    EXC -->|"Spike-timing trace (tr_pre * sp_e)"| GATE["Emergent Plasticity Gate (NO lr * gamma cheat)"]
    GATE --> FAST["w_fast (tau_2, lambda_fast = 0.965)"]
    FAST <-->|"kappa_12 = 0.08"| MID["z_mid (bridge state)"]
    MID <-->|"kappa_23 = 0.04"| SLOW["z_slow (tau_4, lambda_slow = 0.996)"]
```

## 3. Non-Circular Matched Falsification Ladder

```mermaid
flowchart LR
    B0["B0: Bare Frozen M1"] --> B1["B1: Static Ridge Adapter (Rule A only)"]
    B1 --> B2["B2: Tuned Single-Timescale DeltaNet"]
    B2 --> B3["B3: Rate-Only 4-Timescale PR Cortex"]
    B3 --> N0["N_ctx_no_osc: Spiking Phase-Scrambled (matched rate)"]
    N0 --> N1["N_ctx_subset: Full Spiking + Oscillatory (W_3)"]
    N1 --> N2["N_ctx_allparam: Full Spiking (ALL layers, rho(Gamma) < 1)"]
    N1 --> AB["Ablations: -H_homeostasis, -cascade, -PR_fb"]
```

---

## 4. Core Mathematical Equations

### A. 4-Factor Zero-RAM-in-`N` Decompression (`codec.py`)

$$W_{ij}^{\text{base}} = s_{c_j}\,\sigma\!\big(x_{c_i}^\top O\, x_{c_j}\big) \cdot K_D(r_i, r_j;\, \rho) \cdot G(a_i, a_j) \cdot M_{ij}^{\text{hash}}$$

- $s_{c_j} \in \{+1, -1\}$ enforces Dale's law (`E: +1`, `PV/SST/VIP: -1`); $\sigma(z) = (1 + e^{-z})^{-1} \ge 0$.
- $K_D = \rho^{\max(0,\,|a_i - a_j|-1)} \exp(-\lambda |r_i - r_j|)$ (fractal block locality + exponential distance rule).
- $G(a_i, a_j)$ encodes sensory-to-association gradient (`Area 1` fast $\tau_{\min}=12\text{ ms}$ $\to$ `Area A` slow $\tau_{\max}=85\text{ ms}$) and Predictive Routing polarity (FF E$\to$E + E$\to$PV; FB L5/6 E$\to$SST/VIP).

### B. 4-Timescale Coupled Cascade (`hdp_cascade.py`)

$$\tau_k \frac{dz_k}{dt} = -(z_k - z_{k,\text{eq}}) + G_k(H, \text{NM}, \text{band})\,\Phi_k(\text{pre}, \text{post}) + \kappa_{k,k-1}(z_{k-1} - z_k) + \kappa_{k,k+1}(z_{k+1} - z_k)$$

with boundary conditions $\kappa_{1,0} = \kappa_{4,5} = 0$ and nonnegative couplings $\kappa_{12}=0.08$, $\kappa_{23}=0.04$. Crucially, plasticity gating uses **realized causal spike-timing trace overlap** `mean(tr_pre * sp_e)` ($\tau_{\text{STDP}}=18\text{ ms}$), **never** a hand-coded `lr * gamma_power`.

### C. Theorem 1 — Zero-Harm & Multi-Layer Small-Gain ISS Stability (`coupling.py`)

1. **Exact zero-init identity ($\alpha_l = 0$):**
   `max_abs_diff_subset = 0.0`, `max_abs_diff_all_param = 0.0`, `exact_identity = 1.0`.
2. **Parallel small-gain bound:**
   $\sum_l |\alpha_l| L_{M,l} L_{\Phi,l} \|E_{\text{in},l}\| \|D_{\text{out},l}\| = \mathbf{0.126 < 1}$ (`is_iss_stable = true`).
3. **Series all-layer spectral radius bound:**
   $\rho(\Gamma) = \mathbf{0.2499 < 1}$ (`spectral_norms_w = [1.018, 0.652, 0.451]`, `multipliers = [1.12, 1.12, 1.12]`, `is_iss_stable = true`).

---

## 5. Observed 8-Seed Rung 1 Results (Verbatim from Receipt)

Bayes-optimal noise floor: `0.0064`. Tuned `B2_deltanet`: `eta = 0.60, lam = 0.95` (tuned on seed `12018`).

| Arm | Overall MSE | P1 Rule A | P2 Rule B | P3 Shock `4x` | P4 Rule C | P5 Revisit A (first 15) | Write Rate P4 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_frozen_M1` | `0.3852` | `0.3729` | `0.3837` | `0.3774` | `0.4170` | `0.3788` | `0.000` |
| `B1_static_adapter` | `1.5508` | `0.0251` | `0.7142` | `5.9880` | `0.9919` | `0.0403` | `0.000` |
| `B2_deltanet` | **`0.1220`** | `0.1282` | `0.1401` | **`0.1266`** | `0.0815` | `0.2378` | `1.000` |
| `B3_rate_PR_cortex` | `0.2663` | `0.2978` | `0.3135` | `0.2392` | `0.1716` | `0.3639` | `0.914` |
| `N_ctx_subset` | `0.2871` | `0.3110` | `0.3228` | `0.2588` | `0.2282` | `0.3597` | `0.953` |
| `N_ctx_allparam` | `0.2871` | `0.3109` | `0.3227` | `0.2588` | `0.2282` | `0.3596` | `0.953` |
| `N_ctx_no_osc` | `0.2886` | `0.3126` | `0.3247` | `0.2613` | `0.2275` | `0.3613` | `0.953` |
| `N_ctx_no_H` | `0.2765` | `0.3215` | `0.3321` | `0.1650` | `0.2403` | `0.3602` | `0.957` |
| `N_ctx_no_cascade` | `0.2882` | `0.3078` | `0.3170` | `0.2826` | `0.2235` | `0.3545` | `0.953` |
| `N_ctx_no_PR` | `0.2790` | `0.3068` | `0.3176` | `0.2513` | `0.2073` | `0.3614` | `1.000` |

### Exact Paired Sign-Flip Contrasts (`n = 8` dev seeds; rate match `mean_sp_in`: `0.2380` vs `0.2383`, `|Δ| = 0.00025`)

| Contrast | Mean Diff | 95% CI | Exact `p_sign_flip` | Interpretation |
| --- | :---: | :---: | :---: | --- |
| `N_ctx_subset - B0` (overall MSE) | **`-0.0981`** | `[-0.1123, -0.0838]` | **`0.0078`** (`8/8`) | Clear zero-backprop tracking win over frozen `M1` |
| `N_ctx_subset - no_osc` (overall MSE) | **`-0.0015`** | `[-0.0020, -0.0010]` | **`0.0078`** (`8/8`) | Small unanimous non-circular oscillation gain at exact matched rate |
| `N_ctx_subset - no_osc` (`stdp_coinc`) | **`+0.0054`** | `[+0.0041, +0.0067]` | **`0.0078`** (`8/8`) | Coherent gamma raises causal STDP coincidences at exact matched rate |
| `N_ctx_subset - no_PR` (`write_rate_p4`) | **`-0.0469`** | `[-0.0937, -0.0001]` | **`0.0078`** (`8/8`) | Predictive Routing lowers write rate on predictable stretches |
| `N_ctx_subset - B2` (overall MSE) | **`+0.1652`** | `[+0.1566, +0.1738]` | `0.0078` (`0/8`) | **Honest negative (v1):** `lr_fast = 0.08` vs `B2 eta = 0.60` (~7.5× step-size gap) |
| `N_ctx_subset - B3` (overall MSE) | **`+0.0208`** | `[+0.0169, +0.0247]` | `0.0078` (`0/8`) | **Honest negative (v1):** rate-only gate `0.72` > spiking `plastic_gate` |
| `N_ctx_subset - no_H` (`shock4x` MSE) | **`+0.0939`** | `[+0.0856, +0.1021]` | `0.0078` (`0/8`) | **Honest negative (v1):** dividing `x_t` by `h_norm` slowed step-size adaptation under scale-normalized targets |
| `N_ctx_subset - no_cascade` (`revisit15`) | `+0.0052` | `[-0.0072, +0.0176]` | `0.3516` | Null at v1 `lr_fast` (slow anchor barely charged during Phase 1) |
| `N_ctx_allparam - N_ctx_subset` (overall) | `-0.00001` | `[-0.00006, +0.00004]` | `0.5938` | Equivalent under small conservative `alpha_l = 0.12` |

### Scale-Invariance Decompression Check (`codec.py`)

| `(A, L, N)` | Genome Bytes | Est. Edges | Dense `W` (MB) | Per-Edge Elig (MB) | Factorized `H + LR` (MB) | Dense Compression | Elig Savings | Dale Verified |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1-6-180` | `530 B` | `7,128` | `0.124` | `0.082` | `0.008` | `244.5×` | `9.9×` | `true` |
| `3-6-540` | `530 B` | `33,048` | `1.112` | `0.378` | `0.025` | `2,200.8×` | `15.3×` | `true` |
| `3-6-18000` | `532 B` | `36,720,000` | `1,235.962` | `420.227` | `0.824` | **`2,436,090×`** | **`510.0×`** | `true` (on-the-fly) |

---

## 6. Key Diagnostic Takeaways & Next Step (Stage 1B → Rung 2)

1. **What v1 already proved cleanly:**
   - The `530–532 B` genome compresses `3-6-18k` by **2.44 million×** vs dense `W`, saving **510×** on eligibility RAM (`48 B/neuron`).
   - Theorem 1 holds exactly (`max_abs_diff = 0.0`, parallel sum `0.126 < 1`, series `rho(Gamma) = 0.2499 < 1`).
   - **Non-circular oscillatory effect verified at exact matched rate (`mean_sp_in` `0.2380` vs `0.2383`, `|Δ| = 0.00025`, `8/8`, `p = 0.0078`):** coherent spiking raises causal `stdp_coinc` (`+0.0054`) and improves overall MSE (`-0.0015`) over phase-scrambled spiking.
   - Predictive Routing cuts write rate on predictable Phase 4 stretches (`-0.0469`, `p = 0.0078`).
2. **Exact v1 flaws to fix in Stage 1B (rate-matched comparison + Rung 2 Transformer):**
   - Match `N_ctx`'s effective learning rate (`lr_fast * mean(plastic_gate)`) fairly to `B2`'s `eta` so `N_ctx` vs `B2` tests **architecture**, not a 7.5–20× learning-rate handicap.
   - Separate **surprise-driven synaptic silence** (stronger Predictive Routing gate) from `lr_fast` so `write_rate_p4` drops substantially (e.g., `< 0.30`) during predictable stretches.
   - Test **Rung 2 (small frozen JAX Transformer, beyond-window `T >> W` associative rule switching)** where `B2` single-timescale forgetting and `N_ctx` multi-timescale cascade retention separate dramatically.

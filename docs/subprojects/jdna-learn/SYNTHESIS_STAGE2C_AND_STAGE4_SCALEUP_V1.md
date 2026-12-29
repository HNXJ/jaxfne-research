# `jdna-learn` Stage 2C (Delayed Scalar-Population Axonal CTC) & Stage 4 (6-Layer `F_large` + `10-6-100k` Codec) Synthesis

- **Series:** `S8` (`manifests/series_catalog.json`)
- **Execution authority:** `jaxfne==0.5.19` (`jdna_learn_cascade_v1`)
- **Baseline SHA:** `f34c74864c13f3adcff0b6e23023edfddae210cb` (`origin/dev`)
- **Development seeds:** `JDNA_LEARN_DEV_SEEDS_8 = [12018..12025]` (`n = 8` independent network/stream realizations)
- **Firewall & holds:** `empirical_omission_data_accessed = False`, `conf_seeds_accessed = False` (`JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` remain owner-locked)
- **Receipts:**
  - `results/jdna_learn_stage2c_delayed_ctc_v1.json` (`11.603 s`, CPU)
  - `results/jdna_learn_stage4_scaleup_v1.json` (`10.854 s`, CPU)

---

## 1. Architecture & Mathematical Formulation

### 1.1 Stage 2C Repair: Delayed Scalar-Population Axonal CTC

Stage 2B revealed that zero-delay per-channel excitability `e_j(t) = v_{e,j}(t) - 1.2 g_{\mathrm{GABA},j}(t)` induces negative covariance between instantaneous drive `p_{\mathrm{in,base},j}` and `ctc_norm` due to post-spike membrane reset `v_{e,j} \leftarrow 0`, causing a `-0.0111` rate mismatch and `-0.00435` STDP coincidence loss (`p = 0.0078`).

Stage 2C replaces per-channel zero-delay modulation with a **scalar population excitability signal** propagated through a strictly causal axonal delay ring buffer (`d \in \{0, 2, 4\}\text{ ms}`):

$$
e_{\mathrm{pop}}(t) = \frac{1}{P}\sum_{j=1}^{P}\bigl(v_{e,j}(t) - 1.2\,g_{\mathrm{GABA},j}(t)\bigr), \qquad
e_{\mathrm{del}}(t) = e_{\mathrm{pop}}(t - 1 - d),
$$

$$
\bar{e}(t) = 0.92\,\bar{e}(t-1) + 0.08\,e_{\mathrm{del}}(t), \qquad
m(t) = \operatorname{clip}\!\bigl(1 + 0.70\tanh\!\bigl(3\,[e_{\mathrm{del}}(t) - \bar{e}(t-1)]\bigr),\, 0.35,\, 1.65\bigr),
$$

$$
\bar{m}(t) = 0.96\,\bar{m}(t-1) + 0.04\,m(t), \qquad
p_{\mathrm{in},j}(t) = \operatorname{clip}\!\left(p_{\mathrm{in,base},j}(t)\cdot \frac{m(t)}{\max(\bar{m}(t-1),\,0.25)},\;0,\;0.90\right).
$$

Because $m(t)/\bar{m}(t-1)$ is identical across all channels $j$, channel-wise reset covariance vanishes by construction while temporal phase modulation across the 20 ms E–PV cycle is preserved. The uniform-timing control (`spiking_ctc_delayed_scrambled`) uses $p_{\mathrm{in,base},j}(t)$ directly (time-mean multiplier $= 1$).

```mermaid
flowchart LR
  VE["Pop states (v_e, g_gaba)"] --> EPOP["Scalar e_pop(t) = mean(v_e - 1.2 g_gaba)"]
  EPOP --> RING["Causal delay ring buffer (d in 0, 2, 4 ms)"]
  RING --> EMA["Causal EMA e_bar(t) and m(t)"]
  EMA --> NORM["Scalar ratio m(t) / m_bar(t-1)"]
  NORM --> PIN["Broadcast to p_in,j(t) (zero channel cov)"]
  PIN --> STDP["STDP coincidence integral (tau = 18 ms)"]
```

### 1.2 Stage 4 Scale-Up: Frozen 6-Layer Transformer `F_large` & Theorem 1

`F_large` scales the host Transformer from `4` layers (`d=32, W=16, V=16, T=320`) to **`6` layers** (`L_F=6, d_{\mathrm{model}}=64, n_{\mathrm{heads}}=4, d_{\mathrm{ff}}=128, V=32, W=32, T=400 \gg W`):

$$
\mathcal{L}_0(x_t) = \mathrm{Head}\bigl(\mathrm{LN}_f(h^{(6)}_t)\bigr), \qquad
\mathcal{L}(x_t) = \mathcal{L}_0(x_t) + \bigl(W_{\mathrm{fast},t} + g_{\mathrm{slow},t} Z_{\mathrm{slow},t}\bigr)\,x_{\mathrm{eff},t}.
$$

Theorem 1 generalizes verbatim to $L_F = 6$ via the $7 \times 7$ interconnection matrix $\Gamma$:

$$
\rho(\Gamma) = 0.4374 < 1, \qquad
\max_v \bigl|\mathcal{L}(x_t; \alpha_l = 0, \Delta\mathcal{L} = 0) - \mathcal{L}_0(x_t)\bigr| = 0.0.
$$

```mermaid
flowchart TD
  G["JDNA(10, 6, 100k) Genome (541 B)"] --> DEC["On-the-fly 4-factor decompression (73.94M x)"]
  DEC --> DALE["Dale-law check (8192 sampled edges, 0 self-loops)"]
  TOK["Rolling causal window (W=32, T=400 >> W)"] --> FL["Frozen 6-layer Transformer F_large (d=64, V=32)"]
  FL --> TAP["Tap h^(2) -> cortical step + HDP cascade"]
  TAP --> PR["PR silence gate (writes 0.204 vs 1.000)"]
  PR --> ADD["Additive readout delta_logits"]
  FL --> ADD
  ADD --> SCORE["Score target y_t (strictly before err_t update)"]
```

---

## 2. Empirical Results (`DEV_SEEDS_8`, `n = 8`)

### 2.1 Stage 2C — Delayed Scalar-Population Axonal CTC (Frozen 4-Layer `F`)

- **Theorem 1:** `max_abs_diff = 0.0`, `rho(Gamma) = 0.3019 < 1` (`is_iss_stable = True`).
- **Tuned `B2_deltanet`:** `eta = 3.0, lam = 0.94` (tuned on seed `12018`).

| Arm | `acc_overall` | `ce_overall` | `acc_b3_shock_odd` | `acc_b4_rev20` | `write_b3_pred` | `mean_sp_in` | `stdp_coinc` |
|---|---|---|---|---|---|---|---|
| `B0_frozen_F` | 0.0355 | 2.8479 | 0.0063 | 0.0500 | 0.0000 | — | — |
| `B2_deltanet` | 0.5684 | 1.6164 | 0.9094 | 0.3500 | 1.0000 | — | — |
| `B3_rate_PR` | 0.5816 | 1.7962 | 0.9219 | 0.2750 | 0.1924 | 0.1221 | 0.00660 |
| `N_ctx_ctc_ch0` | 0.4883 | 2.0684 | 0.9109 | 0.1875 | 0.2664 | 0.1968 | 0.01987 |
| `N_ctx_ctc_d0` | 0.4992 | 2.0577 | 0.9125 | 0.1875 | 0.2650 | 0.2069 | 0.02328 |
| `N_ctx_ctc_d2` | 0.4984 | 2.0576 | 0.9109 | 0.1938 | 0.2651 | 0.2073 | 0.02343 |
| `N_ctx_ctc_d4` | 0.4969 | 2.0591 | 0.9125 | 0.1875 | 0.2653 | 0.2075 | 0.02323 |
| `N_ctx_ctc_delayed_no_osc` | 0.5008 | 2.0549 | 0.9094 | 0.2000 | 0.2649 | 0.2079 | 0.02423 |

| Paired Contrast | Mean Δ | 95% CI | `p_sign_flip` | Interpretation |
|---|---|---|---|---|
| `d2 - ch0` (`stdp_coinc`) | **+0.00355** | [+0.00312, +0.00399] | **0.00781** | Recovers ~82% of Stage 2B's `-0.00435` deficit |
| `d2 - ch0` (`acc_overall`) | +0.01016 | [-0.00008, +0.02039] | 0.06250 | Borderline accuracy improvement |
| `d0 - no_osc` (`mean_sp_in`) | -0.00094 | [-0.00212, +0.00023] | 0.10938 | Rate match PASS (`|Δ| < 0.001`) |
| `d2 - no_osc` (`mean_sp_in`) | -0.00062 | [-0.00144, +0.00021] | 0.14844 | Rate match PASS (`|Δ| < 0.001`) |
| `d4 - no_osc` (`mean_sp_in`) | -0.00041 | [-0.00147, +0.00065] | 0.36719 | Rate match PASS (`|Δ| < 0.001`) |
| `d0 - no_osc` (`stdp_coinc`) | -0.00094 | [-0.00153, -0.00036] | 0.01563 | Small negative residual (preserved) |
| `d2 - no_osc` (`stdp_coinc`) | -0.00080 | [-0.00148, -0.00012] | 0.02344 | Small negative residual (preserved) |
| `d4 - no_osc` (`stdp_coinc`) | -0.00099 | [-0.00163, -0.00036] | 0.00781 | Small negative residual (preserved) |
| `d2 - no_osc` (`acc_overall`) | -0.00234 | [-0.00996, +0.00527] | 0.57031 | Null behavioral difference |
| `d2 - no_osc` (`ce_overall`) | +0.00267 | [-0.00036, +0.00569] | 0.07031 | Null / trend slightly higher CE |
| `d2 - B0` (`acc_overall`) | **+0.46289** | [+0.42585, +0.49993] | **0.00781** | Strong beyond-window lift over frozen `F` |
| `d2 - B2` (`acc_overall`) | -0.06992 | [-0.08786, -0.05199] | 0.00781 | Spiking trails tuned `B2` (preserved) |

**Diagnosis:** Moving from per-channel zero-delay (`ch0`) to scalar-population axonal CTC (`d0/d2/d4`) eliminates the `-0.0111` rate-match confound (`|Δ| ≤ 0.00094`, all `p ≥ 0.1094`) and recovers ~82% of the STDP coincidence loss (`+0.00355, p = 0.0078`). However, scalar population excitability alone does not yet confer a positive phase-locking advantage over uniform timing (`d2 - no_osc` `stdp_coinc = -0.00080`, `acc = -0.00234`).

### 2.2 Stage 4 — Frozen 6-Layer `F_large` (`d=64, W=32, V=32, T=400`)

- **Theorem 1:** `max_abs_diff = 0.0`, `rho(Gamma) = 0.4374 < 1` (`is_iss_stable = True`).
- **Tuned `B2_deltanet`:** `eta = 4.5, lam = 0.93` (tuned on seed `12018`).

| Arm | `acc_overall` | `ce_overall` | `acc_b2_pred` | `acc_rev25` | `write_b2_pred` | `mean_sp_in` | `stdp_coinc` |
|---|---|---|---|---|---|---|---|
| `B0_frozen_F_large` | 0.0572 | 3.5583 | 0.1250 | 0.0700 | 0.0000 | — | — |
| `B2_deltanet` | 0.4700 | 2.1789 | 0.9931 | 0.2250 | 1.0000 | — | — |
| `B3_rate_PR` | 0.4666 | 2.3676 | 0.9931 | 0.1800 | 0.1582 | 0.1237 | 0.00717 |
| `N_ctx_ctc_d2` | 0.3656 | 2.6615 | 0.9875 | 0.1250 | 0.2044 | 0.2150 | 0.02464 |
| `N_ctx_ctc_d2_no_osc` | 0.3669 | 2.6607 | 0.9875 | 0.1300 | 0.2045 | 0.2162 | 0.02475 |
| `N_ctx_ctc_d2_no_PR` | 0.4456 | 2.3593 | 0.9903 | 0.1550 | 1.0000 | 0.2712 | 0.02827 |

| Paired Contrast | Mean Δ | 95% CI | `p_sign_flip` | Interpretation |
|---|---|---|---|---|
| `N_ctx_ctc_d2 - B0` (`acc_overall`) | **+0.30844** | [+0.22142, +0.39545] | **0.00781** | Strong scale-up lift over frozen `F_large` |
| `N_ctx_ctc_d2 - B0` (`ce_overall`) | **-0.89688** | [-0.96349, -0.83027] | **0.00781** | Strong CE reduction over frozen `F_large` |
| `N_ctx_ctc_d2 - B2` (`write_b2_pred`) | **-0.79565** | [-0.80536, -0.78594] | **0.00781** | **`4.9×` fewer writes** than `B2` |
| `N_ctx_ctc_d2 - B2` (`acc_overall`) | -0.10437 | [-0.12962, -0.07913] | 0.00781 | Spiking trails tuned `B2` (preserved) |
| `N_ctx_ctc_d2 - no_PR` (`write_b2_pred`) | **-0.79565** | [-0.80536, -0.78594] | **0.00781** | PR silence gate drives write savings |
| `N_ctx_ctc_d2 - no_PR` (`acc_overall`) | -0.08000 | [-0.09089, -0.06911] | 0.00781 | Write-efficiency vs accuracy trade-off |
| `N_ctx_ctc_d2 - no_osc` (`mean_sp_in`) | -0.00127 | [-0.00195, -0.00058] | 0.01563 | Tiny rate delta (`|Δ| = 0.0013 < 0.005`) |
| `N_ctx_ctc_d2 - no_osc` (`stdp_coinc`) | -0.00011 | [-0.00064, +0.00042] | 0.67188 | Null STDP coincidence difference |
| `N_ctx_ctc_d2 - no_osc` (`acc_overall`) | -0.00125 | [-0.00572, +0.00322] | 0.75000 | Null behavioral difference |

### 2.3 Stage 4 — `10-6-100k` Zero-Materialization Biological Codec Check

| Metric | Value |
|---|---|
| Genome size | **`541 B`** (`< 2 KB`) |
| Dense `W` equivalent | `38,146.97 MB` (`~38.1 GB`) |
| **Compression ratio vs dense `W`** | **`73,937,153.4×` (`7.39e7×`)** |
| Estimated sparse edges | `382,000,000` (`382M`) |
| Per-edge eligibility (`3×4 B/edge`) | `4,371.64 MB` |
| Factorized `H + LR` (`rank_r = 8`) | `4.58 MB` (`48.0 B/neuron`) |
| **Eligibility savings factor** | **`955.0×`** |
| `w_dense_materialized` | `False` |
| Sampled edges (`evaluate_edge_block`) | `8,192` (`342` nonzero) |
| Dale's law / Finite / No self-loops | `True` / `True` / `True` |

---

## 3. Honest Boundaries & Next Step

1. **Established positives:**
   - Delayed scalar-population CTC eliminates Stage 2B's `-0.0111` rate mismatch and recovers ~82% of the STDP coincidence loss (`+0.00355, p = 0.0078`).
   - `jdna-learn` scales cleanly to a 6-layer `d=64, W=32, V=32` frozen Transformer (`max_abs_diff = 0.0, rho(Gamma) = 0.4374 < 1`, `+30.8%` accuracy over `B0`, `4.9×–6.3×` fewer writes under PR silence gating).
   - `JDNA(10, 6, 100k)` achieves **`73.94M×`** compression vs dense `W` and **`955.0×`** eligibility savings with exact Dale's law.
2. **Preserved honest negatives:**
   - Endogenous scalar-population CTC does **not** beat uniform timing on either `F` (`d2 - no_osc` `stdp_coinc = -0.00080, p = 0.0234`; `acc = -0.00234, p = 0.5703`) or `F_large` (`stdp_coinc = -0.00011, p = 0.6719`; `acc = -0.00125, p = 0.7500`).
   - Spiking `N_ctx_ctc_d2` trails tuned `B2_deltanet` in accuracy on both `F` (`-0.0699`) and `F_large` (`-0.1044`) while trading accuracy for `4.9×` fewer writes via PR silence gating (`N_ctx_ctc_d2 - no_PR`: `acc -0.0800, write -0.7956`).
3. **Next milestone:** [`SPEC_JDNA_LEARN_PROSPECTIVE_CONFIRM_V1.md`](SPEC_JDNA_LEARN_PROSPECTIVE_CONFIRM_V1.md) (`UNSIGNED — OWNER-HELD` pending explicit HN authorization before touching `JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]`).

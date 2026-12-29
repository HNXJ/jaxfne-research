# Stage 6E — Jacobian-Propagating Forward Eligibility vs Exact RTRL & Fixed Buffers (`V1`)

**Verdict:** **`CLOSE_LOCAL_ELIGIBILITY_BRANCH` (`F1 = TRUE`, `F4 = TRUE`, `F2 = FALSE`, `F3 = FALSE`, `F5 = FALSE`).** Stages 6A, 6B, 6C, and 6D (including `D1–D5` and `E1–E5` negative results) are preserved untouched. Three decisive findings:

1. **All gradient & algebraic identities verified (`F1 = TRUE`, 6/6 checks):** exact forward sensitivity (`RTRL_Exact`) matches central finite differences across all `396` dense Dale-`W_rec` parameters (`max_abs_err = 3.177e-09`, `max_rel_err = 3.177e-09`); on diagonal `W_rec`, `DiagJac_Sym == RTRL_Exact` (`0.000e+00`) and matches FD (`2.915e-09`); `B_online_rnn_bptt1 == RTRL_Trunc1` (`3.331e-16`); online `d_t = 0` reduction `DiagJac_DFA(d_t=0) == CA_DFA_Imm` (`0.000e+00`).
2. **Dense-`W_rec` alignment flips the Stage 6D diagnosis:** with a leaky recurrent cell and true Jacobian propagation, **diagonalization is cheap (`DiagJac_Sym` cosine vs `RTRL_Exact` = `+0.9410`, norm ratio `0.9079`, matching `B_online_rnn_bptt1` at `+0.9395`), while fixed random Dale feedback (`DFA`) destroys gradient alignment even with exact forward sensitivity (`RTRL_DFA` cosine = `−0.1861`, `DiagJac_DFA` = `−0.0523`, `CA_DFA_Imm` = `−0.0417`).**
3. **No distinctive advantage over fixed lag buffers (`F3 = FALSE`, `F5 = FALSE`):** `DiagJac_DFA` beats `CA_DFA_Imm` in `0/3` primary regimes (`R1`: `+39.87` regret; `R2`: `+30.80`; `R3`: `+8.33`, `−0.0136` acc) and loses to `B_lag_buffer_k2` on **all four** temporal regimes (`R1`: `−0.3535`, `R2`: `−0.0575`, `R3`: `−0.0326`, `R4` memory-budget: `−0.0529`). The small positive `R3` gains seen for `DiagJac_DFA − CA_DFA_Imm` at `fixed_eta_005` (`+0.0109`) and `fixed_eta_015` (`+0.0186`) track larger hidden update norms (`mdh = 0.035 vs 0.023`, `0.099 vs 0.064`) and vanish under `norm_matched_008` (`+0.0091 [−0.0007, +0.0192]`, `Δreg = +1.65 [−1.30, +5.12]`).
4. **Honest `F2` assay caveat (zero post-hoc retuning):** `F2_assay_and_nulls = FALSE` solely because `RTRL_Exact` stalled below threshold on `R3_distractor_latch` (`0.5784 < 0.70`) and `R4_memory_budget` (`0.5725 < 0.66`) under the `R0+R1`-calibrated `η* = 0.20` (small initial hidden gradient norm `mdh = 0.044` / `0.034`). The `norm_matched_008` audit confirms that normalizing hidden steps immediately lifts `RTRL_Exact` to `0.6436` (matching `B_lag_buffer_k2` `0.6413`), while `DiagJac_DFA` (`0.6321`) remains statistically tied with `CA_DFA_Imm` (`0.6230`) and below `B_lag_buffer_k2`. Because `R1` and `R2` pass `F2` cleanly and the `R3` norm-matched control shows no local-DFA advantage over fixed buffers, the frozen closure decision `CLOSE_LOCAL_ELIGIBILITY_BRANCH` stands.

- **Module:** `jomission/jdna_learn/stage6e_jacobian_eligibility.py`
- **Runner:** `scripts/run_jdna_learn_stage6e_jacobian_eligibility.py` (`script_sha256 = f9e25f450381499cb72eefac6cb96c40dc5951c348cc4d2834b3d9b2e2536db9`)
- **Receipt:** `results/jdna_learn_stage6e_jacobian_eligibility_v1.json` (`git_sha = eb147c20e95cc1ce551fa4a9b05d4560dd641c92`, `code_dirty = true`, `elapsed = 239.34 s`)
- **Firewall & holds:** `seal_test_accessed = false`, `conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`; Stages 6A–6D untouched.

## 1. Leaky Recurrent Cell, Exact Forward Sensitivity & Diagonal Jacobian Eligibility

With deterministic log-spaced timescales $\tau = \operatorname{geomspace}(0.5, 6.0, r_h)$ and leak rate $\alpha = 1 - \exp(-1/\tau)$:

$$
u_t = P_{\mathrm{in}} h_t + W_{\mathrm{rec}} s_{t-1} + b_1, \qquad
s_t = (1 - \alpha) \odot s_{t-1} + \alpha \odot \tanh(u_t), \qquad
a_t = \alpha \odot (1 - \tanh^2(u_t))
$$

$$
J_t = \operatorname{diag}(1 - \alpha) + \operatorname{diag}(a_t)\,W_{\mathrm{rec}}, \qquad
d_t = \operatorname{diag}(J_t) = (1 - \alpha) + a_t \odot \operatorname{diag}(W_{\mathrm{rec}})
$$

Exact forward sensitivity (`RTRL_Exact` / `RTRL_DFA`) propagates the full tensor $G_t = J_t G_{t-1} + \operatorname{diag}(a_t)\,\mathrm{pre}_t$, whereas the strictly synapse-local diagonal rule (`DiagJac_Sym` / `DiagJac_DFA`) propagates only:

$$
E_t^{(P)} = d_t \odot E_{t-1}^{(P)} + a_t h_t^\top, \qquad
E_t^{(R)} = d_t \odot E_{t-1}^{(R)} + a_t s_{t-1}^\top, \qquad
E_t^{(b)} = d_t \odot E_{t-1}^{(b)} + a_t
$$

with $L_t = W_{\mathrm{fast}}^\top e_t$ (`Sym`) or $L_t = B_{\mathrm{dfa}} e_t$ (`DFA`). Setting $d_t \equiv 0$ recovers `CA_DFA_Imm` bit-for-bit (`0.000e+00`).

```mermaid
flowchart LR
    G["F1 Grad Verify: 6/6 PASS (FD 3.18e-9)"] --> A1["DiagJac_Sym cos = +0.941 vs RTRL"]
    G --> A2["RTRL_DFA cos = -0.186 vs RTRL"]
    G --> A3["DiagJac_DFA cos = -0.052 vs RTRL"]
    A1 --> R["R1-R4 Evaluation vs Fixed Buffers"]
    A2 --> R
    A3 --> R
    R --> C["CLOSE_LOCAL_ELIGIBILITY_BRANCH (F2/F3/F5 FALSE)"]
```

## 2. Numerical Gradient Verification (`F1`) & Dense-`W_rec` Alignment (`DEV_SEEDS_4`)

| Check | `max_abs_err` | `max_rel_err` | Threshold | Pass |
|---|---:|---:|---:|---|
| `RTRL_Exact` vs central FD (`396` dense params) | `3.177e-09` | `3.177e-09` | `< 1e-7` / `< 1e-6` | YES |
| Diagonal `W_rec`: `DiagJac_Sym` vs `RTRL_Exact` | `0.000e+00` | `0.000e+00` | `< 1e-12` | YES |
| Diagonal `W_rec`: `DiagJac_Sym` vs central FD | `2.915e-09` | `2.915e-09` | `< 1e-7` | YES |
| `B_online_rnn_bptt1` vs `RTRL_Trunc1` | `3.331e-16` | `3.331e-16` | `< 1e-12` | YES |
| `DiagJac_DFA(d_t=0)` vs `CA_DFA_Imm` (online rollout) | `0.000e+00` | `0.000e+00` | `== 0.0` | YES |

| Mode (dense Dale `W_rec`, `seq_len = 12`, `DEV_SEEDS_4`) | Mean Cosine vs `RTRL_Exact` | Mean Norm Ratio vs `RTRL_Exact` |
|---|---:|---:|
| `DiagJac_Sym` | **+0.9410** | 0.9079 |
| `B_online_rnn_bptt1` | +0.9395 | 0.7976 |
| `CA_DFA_Imm` | −0.0417 | 0.4720 |
| `DiagJac_DFA` | −0.0523 | 0.6608 |
| `RTRL_DFA` | −0.1861 | 0.7079 |

## 3. Resource Accounting & Analytical Ceilings

| Arm | `r_h=12` Active / Extra / Total Floats | `r_h=4` Total Floats (`<= 224` Cap) | `η*` (`r12` / `r4`) |
|---|---:|---:|---:|
| `RTRL_Exact` | 396 / 4176 / 4572 | 436 (`over_budget`) | 0.20 / 0.20 |
| `RTRL_DFA` | 396 / 4176 / 4572 | 436 (`over_budget`) | 0.20 / 0.20 |
| `DiagJac_Sym` | 396 / 348 / 744 | 184 (OK) | 0.35 / 0.35 |
| `DiagJac_DFA` | 396 / 348 / 744 | **184 (OK)** | 0.20 / 0.20 |
| `CA_DFA_Imm` | 396 / 0 / 396 | 100 (OK) | 0.35 / 0.35 |
| `B_online_rnn_bptt1` | 396 / 52 / 448 | 128 (OK) | 0.20 / 0.20 |
| `B_lag_buffer_k2` | 192 / 32 / 224 | **224 (OK)** | 0.35 / 0.35 |
| `B_lag_buffer_k6` | 448 / 96 / 544 | 544 (`over_budget`) | 0.20 / 0.20 |
| `JDNA_frozen_rec` | 252 / 0 / 252 | 84 (OK) | 0.35 / 0.35 |
| `B_online_linear` | 64 / 0 / 64 | 64 (OK) | 0.35 / 0.35 |

Analytical ceilings (`p_dom = 0.85`, `p_cue = 0.20`): `Bayes = 0.8500` (`NLL = 0.5875`); `R1`/`R2` memoryless = `0.4500`; `R2` `k2` = `0.5500` (`25%` visible), `k6` = `0.8500`; `R3`/`R4` memoryless = `0.5300` (`20%` visible), `k2` = `0.6452` (`48.8%` visible), `k6` = `0.7661` (`79.0%` visible).

## 4. Verbatim Results Across Fresh `DEV_SEEDS_8` (`elapsed = 239.34 s`)

| Regime | Arm | `acc` | `tail` | `reg` | `conv60` | `mdz` | `mdw` | `mdh` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R0_stationary_linear` | `RTRL_Exact` | 0.8479 | 0.8450 | 145.24 | 50.0 | 0.090 | 0.037 | 0.027 |
| `R0_stationary_linear` | `RTRL_DFA` | 0.8474 | 0.8431 | 145.08 | 50.0 | 0.216 | 0.114 | 0.096 |
| `R0_stationary_linear` | `DiagJac_Sym` | 0.8473 | 0.8438 | 135.05 | 50.0 | 0.292 | 0.107 | 0.078 |
| `R0_stationary_linear` | `DiagJac_DFA` | 0.8472 | 0.8425 | 147.90 | 50.0 | 0.235 | 0.123 | 0.102 |
| `R0_stationary_linear` | `CA_DFA_Imm` | 0.8471 | 0.8431 | 141.48 | 50.0 | 0.393 | 0.160 | 0.112 |
| `R0_stationary_linear` | `B_online_rnn_bptt1` | 0.8479 | 0.8450 | 145.11 | 50.0 | 0.085 | 0.035 | 0.025 |
| `R0_stationary_linear` | `B_lag_buffer_k2` | 0.8443 | 0.8431 | 138.85 | 50.0 | 0.994 | 0.273 | 0.000 |
| `R0_stationary_linear` | `B_lag_buffer_k6` | 0.8407 | 0.8425 | 157.84 | 50.0 | 0.910 | 0.250 | 0.000 |
| `R0_stationary_linear` | `JDNA_frozen_rec` | 0.8475 | 0.8431 | 141.74 | 50.0 | 0.413 | 0.158 | 0.102 |
| `R0_stationary_linear` | `B_online_linear` | 0.8479 | 0.8450 | 106.69 | 50.0 | 0.723 | 0.154 | 0.000 |
| `R0_stationary_linear` | `N_rand_norm_matched` | 0.8477 | 0.8444 | 158.52 | 50.0 | 0.235 | 0.000 | 0.000 |
| `R0_stationary_linear` | `N_alpha0_null` | 0.8479 | 0.8450 | 152.37 | 50.0 | 0.000 | 0.000 | 0.000 |
| `R1_fixed_lag2` | `RTRL_Exact` | 0.6329 | 0.7650 | 480.59 | 361.8 | 0.954 | 0.179 | 0.149 |
| `R1_fixed_lag2` | `RTRL_DFA` | 0.5101 | 0.5737 | 608.86 | 576.9 | 0.725 | 0.164 | 0.128 |
| `R1_fixed_lag2` | `DiagJac_Sym` | 0.5527 | 0.5906 | 575.49 | 299.8 | 1.071 | 0.314 | 0.250 |
| `R1_fixed_lag2` | `DiagJac_DFA` | 0.4473 | 0.4562 | 730.06 | 712.5 | 0.589 | 0.185 | 0.140 |
| `R1_fixed_lag2` | `CA_DFA_Imm` | 0.4491 | 0.4531 | 690.19 | 754.0 | 0.840 | 0.246 | 0.157 |
| `R1_fixed_lag2` | `B_online_rnn_bptt1` | 0.5490 | 0.5869 | 579.63 | 370.9 | 0.831 | 0.175 | 0.146 |
| `R1_fixed_lag2` | `B_lag_buffer_k2` | **0.8008** | **0.8113** | **235.81** | **61.1** | 1.644 | 0.310 | 0.000 |
| `R1_fixed_lag2` | `B_lag_buffer_k6` | 0.7357 | 0.7569 | 318.58 | 76.9 | 1.453 | 0.296 | 0.000 |
| `R1_fixed_lag2` | `JDNA_frozen_rec` | 0.4360 | 0.4494 | 718.72 | 835.6 | 0.818 | 0.250 | 0.140 |
| `R1_fixed_lag2` | `B_online_linear` | 0.4509 | 0.4675 | 602.67 | 628.2 | 1.152 | 0.253 | 0.000 |
| `R1_fixed_lag2` | `N_rand_norm_matched` | 0.4424 | 0.4569 | 879.36 | 840.6 | 0.589 | 0.000 | 0.000 |
| `R1_fixed_lag2` | `N_alpha0_null` | 0.4458 | 0.4606 | 857.06 | 747.1 | 0.000 | 0.000 | 0.000 |
| `R2_variable_lag` | `RTRL_Exact` | 0.5167 | 0.4537 | 607.15 | 485.4 | 0.778 | 0.151 | 0.123 |
| `R2_variable_lag` | `RTRL_DFA` | 0.4774 | 0.4525 | 670.31 | 569.2 | 0.631 | 0.161 | 0.126 |
| `R2_variable_lag` | `DiagJac_Sym` | 0.5030 | 0.4313 | 611.18 | 440.9 | 1.008 | 0.283 | 0.211 |
| `R2_variable_lag` | `DiagJac_DFA` | 0.4636 | 0.4531 | 703.05 | 570.9 | 0.596 | 0.178 | 0.135 |
| `R2_variable_lag` | `CA_DFA_Imm` | 0.4707 | 0.4344 | 672.24 | 527.4 | 0.840 | 0.242 | 0.153 |
| `R2_variable_lag` | `B_online_rnn_bptt1` | 0.5141 | 0.4294 | 607.15 | 485.0 | 0.775 | 0.143 | 0.115 |
| `R2_variable_lag` | `B_lag_buffer_k2` | 0.5211 | 0.4337 | 606.10 | 429.9 | 1.422 | 0.415 | 0.000 |
| `R2_variable_lag` | `B_lag_buffer_k6` | **0.6806** | **0.7438** | **400.88** | **97.0** | 1.406 | 0.315 | 0.000 |
| `R2_variable_lag` | `JDNA_frozen_rec` | 0.4326 | 0.4463 | 721.46 | 553.9 | 0.804 | 0.249 | 0.141 |
| `R2_variable_lag` | `B_online_linear` | 0.4408 | 0.4387 | 606.89 | 734.4 | 1.144 | 0.254 | 0.000 |
| `R2_variable_lag` | `N_rand_norm_matched` | 0.4474 | 0.4531 | 874.59 | 594.5 | 0.596 | 0.000 | 0.000 |
| `R2_variable_lag` | `N_alpha0_null` | 0.4495 | 0.4556 | 850.64 | 547.8 | 0.000 | 0.000 | 0.000 |
| `R3_distractor_latch` | `RTRL_Exact` | 0.5784 | 0.5744 | 454.49 | 64.4 | 0.188 | 0.064 | 0.044 |
| `R3_distractor_latch` | `RTRL_DFA` | 0.6056 | 0.5956 | 443.54 | 58.5 | 0.404 | 0.157 | 0.119 |
| `R3_distractor_latch` | `DiagJac_Sym` | 0.6306 | 0.6206 | 421.16 | 62.0 | 0.493 | 0.178 | 0.126 |
| `R3_distractor_latch` | `DiagJac_DFA` | 0.6086 | 0.6019 | 444.96 | 59.4 | 0.468 | 0.176 | 0.127 |
| `R3_distractor_latch` | `CA_DFA_Imm` | 0.6223 | 0.6125 | 436.63 | 51.4 | 0.640 | 0.236 | 0.137 |
| `R3_distractor_latch` | `B_online_rnn_bptt1` | 0.5784 | 0.5750 | 454.92 | 64.4 | 0.177 | 0.060 | 0.040 |
| `R3_distractor_latch` | `B_lag_buffer_k2` | **0.6413** | **0.6413** | **409.10** | 56.9 | 1.002 | 0.344 | 0.000 |
| `R3_distractor_latch` | `B_lag_buffer_k6` | 0.6194 | 0.6113 | 430.55 | 55.4 | 0.964 | 0.308 | 0.000 |
| `R3_distractor_latch` | `JDNA_frozen_rec` | 0.6312 | 0.6250 | 430.09 | 55.0 | 0.661 | 0.227 | 0.121 |
| `R3_distractor_latch` | `B_online_linear` | 0.6072 | 0.5975 | 419.55 | 56.6 | 0.693 | 0.205 | 0.000 |
| `R3_distractor_latch` | `N_rand_norm_matched` | 0.5429 | 0.5344 | 503.96 | 77.8 | 0.468 | 0.000 | 0.000 |
| `R3_distractor_latch` | `N_alpha0_null` | 0.5340 | 0.5225 | 471.73 | 87.4 | 0.000 | 0.000 | 0.000 |
| `R4_memory_budget` | `RTRL_Exact` (over) | 0.5725 | 0.5662 | 458.13 | 89.5 | 0.154 | 0.052 | 0.034 |
| `R4_memory_budget` | `RTRL_DFA` (over) | 0.5881 | 0.5687 | 455.27 | 66.0 | 0.315 | 0.122 | 0.084 |
| `R4_memory_budget` | `DiagJac_Sym` | 0.6205 | 0.6144 | 432.00 | 61.1 | 0.406 | 0.148 | 0.100 |
| `R4_memory_budget` | `DiagJac_DFA` | 0.5883 | 0.5737 | 454.80 | 66.9 | 0.310 | 0.124 | 0.086 |
| `R4_memory_budget` | `CA_DFA_Imm` | 0.5939 | 0.5806 | 450.26 | 60.5 | 0.393 | 0.158 | 0.089 |
| `R4_memory_budget` | `B_online_rnn_bptt1` | 0.5718 | 0.5669 | 458.46 | 88.1 | 0.147 | 0.049 | 0.032 |
| `R4_memory_budget` | `B_lag_buffer_k2` | **0.6413** | **0.6413** | **409.10** | **56.9** | 1.002 | 0.344 | 0.000 |
| `R4_memory_budget` | `B_lag_buffer_k6` (over) | 0.6194 | 0.6113 | 430.55 | 55.4 | 0.964 | 0.308 | 0.000 |
| `R4_memory_budget` | `JDNA_frozen_rec` | 0.6051 | 0.5875 | 446.15 | 64.4 | 0.459 | 0.161 | 0.078 |
| `R4_memory_budget` | `B_online_linear` | 0.6072 | 0.5975 | 419.55 | 56.6 | 0.693 | 0.205 | 0.000 |
| `R4_memory_budget` | `N_rand_norm_matched` | 0.5417 | 0.5325 | 485.86 | 77.0 | 0.310 | 0.000 | 0.000 |
| `R4_memory_budget` | `N_alpha0_null` | 0.5340 | 0.5225 | 471.73 | 87.4 | 0.000 | 0.000 | 0.000 |

## 5. Paired Bootstrap 95% CIs (Diagonalization vs Spatial vs Temporal vs Buffers)

| Contrast | `R1_fixed_lag2` `Δreg` / `Δacc` | `R2_variable_lag` `Δreg` / `Δacc` | `R3_distractor_latch` `Δreg` / `Δacc` | `R4_memory_budget` `Δreg` / `Δacc` |
|---|---|---|---|---|
| `DiagJac_DFA − CA_DFA_Imm` | `+39.87 [+25.26, +55.42]` / `−0.0018 [−0.0085, +0.0061]` | `+30.80 [+11.43, +50.92]` / `−0.0071 [−0.0154, +0.0010]` | `+8.33 [+5.78, +10.96]` / `−0.0136 [−0.0220, −0.0055]` | `+4.54 [+1.32, +7.25]` / `−0.0055 [−0.0103, −0.0008]` |
| `DiagJac_Sym − RTRL_Exact` | `+94.90 [+86.11, +102.41]` / `−0.0802 [−0.0889, −0.0711]` | `+4.03 [−4.17, +12.28]` / `−0.0136 [−0.0224, −0.0052]` | `−33.33 [−37.22, −30.33]` / `+0.0522 [+0.0404, +0.0648]` | `−26.13 [−28.96, −23.17]` / `+0.0480 [+0.0402, +0.0562]` |
| `RTRL_DFA − RTRL_Exact` | `+128.26 [+77.00, +182.90]` / `−0.1228 [−0.1598, −0.0852]` | `+63.16 [+35.93, +90.84]` / `−0.0393 [−0.0551, −0.0242]` | `−10.95 [−16.11, −6.21]` / `+0.0272 [+0.0158, +0.0404]` | `−2.86 [−10.00, +4.52]` / `+0.0156 [−0.0010, +0.0332]` |
| `DiagJac_DFA − DiagJac_Sym` | `+154.56 [+125.27, +183.72]` / `−0.1054 [−0.1177, −0.0909]` | `+91.86 [+66.32, +116.78]` / `−0.0394 [−0.0492, −0.0310]` | `+23.80 [+16.22, +30.30]` / `−0.0220 [−0.0342, −0.0109]` | `+22.80 [+12.13, +32.85]` / `−0.0322 [−0.0453, −0.0180]` |
| `DiagJac_DFA − B_lag_buffer_k2` | `+494.24 [+465.59, +524.70]` / `−0.3535 [−0.3649, −0.3414]` | `+96.95 [+65.28, +130.25]` / `−0.0575 [−0.0695, −0.0436]` | `+35.86 [+26.69, +44.57]` / `−0.0326 [−0.0434, −0.0231]` | `+45.69 [+32.60, +58.74]` / `−0.0529 [−0.0609, −0.0446]` |
| `DiagJac_DFA − JDNA_frozen_rec` | `+11.34 [−3.97, +28.10]` / `+0.0112 [+0.0046, +0.0194]` | `−18.41 [−32.01, −2.33]` / `+0.0310 [+0.0202, +0.0440]` | `+14.87 [+10.32, +18.71]` / `−0.0226 [−0.0364, −0.0092]` | `+8.65 [+3.36, +13.57]` / `−0.0168 [−0.0314, −0.0046]` |

## 6. Separating Learning-Rule Effects from Learning-Rate & Update-Magnitude Effects

| Mode | Regime | `DiagJac_DFA − CA_DFA_Imm` `Δacc` (`Δreg`) | `DiagJac_Sym − RTRL_Exact` `Δacc` (`Δreg`) | `DiagJac_DFA − DiagJac_Sym` `Δacc` (`Δreg`) |
|---|---|---|---|---|
| `fixed_eta_005` | `R1_fixed_lag2` | `+0.0000` (`+3.43`) | `+0.0000` (`−0.00`) | `+0.0000` (`−15.42`) |
| `fixed_eta_005` | `R2_variable_lag` | `+0.0000` (`+3.87`) | `+0.0000` (`−0.00`) | `+0.0000` (`−13.75`) |
| `fixed_eta_005` | `R3_distractor_latch` | `+0.0109 [+0.0057, +0.0155]` (`−2.24`, `mdh 0.035 vs 0.023`) | `+0.0001` (`+0.01`) | `+0.0184` (`−4.64`) |
| `fixed_eta_015` | `R1_fixed_lag2` | `+0.0002 [−0.0009, +0.0015]` (`+18.42`) | `−0.0623` (`+60.88`) | `−0.0499` (`+109.97`) |
| `fixed_eta_015` | `R2_variable_lag` | `−0.0008 [−0.0021, +0.0004]` (`+15.11`) | `−0.0068` (`+5.52`) | `−0.0440` (`+82.34`) |
| `fixed_eta_015` | `R3_distractor_latch` | `+0.0186 [+0.0136, +0.0243]` (`−4.70`, `mdh 0.099 vs 0.064`) | `−0.0015` (`+0.29`) | `+0.0403` (`−13.25`) |
| `norm_matched_008` | `R1_fixed_lag2` | `−0.0062 [−0.0110, −0.0019]` (`+48.39`) | `−0.0047` (`+23.56`) | `−0.0067` (`+98.07`) |
| `norm_matched_008` | `R2_variable_lag` | `−0.0039 [−0.0060, −0.0017]` (`+30.41`) | `−0.0029` (`+22.38`) | `−0.0054` (`+97.29`) |
| `norm_matched_008` | `R3_distractor_latch` | `+0.0091 [−0.0007, +0.0192]` (`+1.65`, **null**) | `−0.0040` (`−6.63`) | `−0.0076` (`+0.56`) |

Under `norm_matched_008` on `R3_distractor_latch`, `RTRL_Exact` rises to `0.6436` (`mdz = 0.985`), `DiagJac_Sym` to `0.6397`, `DiagJac_DFA` to `0.6321`, and `CA_DFA_Imm` to `0.6230`. Thus, apparent `R3` gains of `DFA` over `Sym`/`RTRL_Exact` at fixed `η` are **update-magnitude effects** from zero-initialized readout symmetry breaking (`mdh = 0.035–0.099` vs `0.002–0.020`), not superior credit assignment.

## 7. Frozen Criteria Disposition (`F1–F6`)

| Criterion | Result | Evidence |
|---|---|---|
| `F1_gradient_verification` | **TRUE** | 6/6 exact checks pass (`RTRL` vs FD `3.177e-09`, diag `W_rec` `0.000e+00`, `BPTT1` vs `Trunc1` `3.331e-16`, `d_t=0` `0.000e+00`) |
| `F2_assay_and_nulls` | **FALSE** | 6/8 subchecks pass (`alpha0=0.0`, `rand_norm_err<1e-12`, `0` NaN/Inf, `R0`/`R1`/`R2` pass); `R3`/`R4` `RTRL_Exact` stalled at `0.5784`/`0.5725` under calibrated `η*=0.20` (`norm_matched_008` diagnostic lifts `R3` `RTRL_Exact` to `0.6436`) |
| `F3_diagjac_improves_over_imm` | **FALSE** | `0/3` primary regimes beat `CA_DFA_Imm` (`R1: +39.87`, `R2: +30.80`, `R3: +8.33`); `R3` fixed-`η` positive contrast vanishes under `norm_matched_008` |
| `F4_spatial_and_diagonal_decomposition` | **TRUE** | Diagonalization preserves `cos=+0.9410` vs `RTRL_Exact`; fixed random `DFA` breaks alignment (`cos=−0.1861` / `−0.0523`) |
| `F5_distinctive_advantage_over_buffers` | **FALSE** | `DiagJac_DFA` trails `B_lag_buffer_k2` on all 4 temporal regimes (`R1: −0.3535`, `R2: −0.0575`, `R3: −0.0326`, `R4: −0.0529`) |
| **`F6_branch_disposition`** | **`CLOSE_LOCAL_ELIGIBILITY_BRANCH`** | Per frozen rule; do not continue incremental eligibility tuning on this branch |

## 8. Branch Closure Decision
- **Close the local scalar-eligibility / fixed-DFA recurrent tuning branch.** Stages 6D and 6E together prove that (i) presynaptic-only traces fail, (ii) diagonal Jacobian propagation matches `RTRL_Exact` closely (`cos = +0.9410`) **only** with aligned feedback, (iii) fixed random Dale feedback (`DFA`) breaks alignment even with exact forward sensitivity (`cos = −0.1861`), and (iv) explicit lag buffers dominate all tested local recurrent learners across fixed-lag, variable-lag, distractor-latch, and strict memory-budget (`224` floats) regimes.
- **Keep downstream LLM integration deferred** and all holds (`SEAL_TEST`, `JDNA_LEARN_CONF_SEEDS_8`, empirical omission firewall) intact.

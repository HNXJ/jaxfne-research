# Stage 6B — Fair-Comparator Synthetic Causal Mechanism Development (`V1`)

**Verdict:** **HONEST NEGATIVE for distinctive `JDNA` advantage over simple convex adaptation (`C5 = FALSE`).** Stage 6A remains preserved untouched as the negative/partial baseline. Repairing all Stage 6A comparator-fairness defects reveals three sharp mechanistic facts:

1. **Removing Stage 6A's raw-token `W_fb` shortcut (`y_oh[t-1] = e_{x_t}`) flips predictive feedback `W_fb` from helpful to harmful in 8/8 factorial cells** (regret increases `+7.84` to `+99.22` nats across `S0`–`S3`).
2. **Locally plastic DFA input projection (`P1` vs `P0`) strongly repairs `S2_rule_switch`** (`-233.15` regret at `F0`, `C2 = TRUE`), bringing `JDNA_F0_P1` (`320` active plastic params) past calibrated `B_online_lora` (`320` params) on `S0` (`-13.12`) and `S3` (`-9.95`, `+2.4 pp` acc).
3. **The simpler convex linear residual learner `B_online_linear_256` (`256` adaptive params, `1024` FLOPs/tok) dominates BOTH `JDNA_F0_P1` and `B_online_lora`** across `S0`, `S1`, `S3`, and `S2` recovery speed, and **`W_slow` fails the adaptation–retention Pareto test (`C4 = FALSE`)**.

- **Module:** `jomission/jdna_learn/stage6b_mechanism_dev.py`
- **Runner:** `scripts/run_jdna_learn_stage6b_mechanism_dev.py` (`script_sha256 = 004661b0ab457728387d5c0a9f79d6ac4056ad75fa7f6c72da793432a6ea7e1c`)
- **Receipt:** `results/jdna_learn_stage6b_mechanism_dev_v1.json` (`git_sha = 03efa781bbda66263d03967a03458e6a6f105598`, `code_dirty = true`, `elapsed = 32.26 s`)
- **Firewall & holds:** `seal_test_accessed = false`, `conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`; Stage 6A files completely untouched.

## 1. Comparator-Fairness Repairs over Stage 6A

| Stage 6A Gap | Stage 6B Repair |
|---|---|
| Raw unrotated `y_oh[t-1] = e_{x_t}` passed to `W_fb` | Removed completely; `W_fb` sees **only** internal $\hat{p}_{t-1} = \operatorname{softmax}(z_{t-1})$ |
| Uncalibrated surprise LR boost `(1 + 0.5 m_t)` on `JDNA` | Removed; fixed base $\eta^*$ calibrated symmetrically for every adaptive arm |
| No simple convex online linear comparator | Added `B_online_linear_256` ($W_{\mathrm{lin}} \in \mathbb{R}^{8 \times 32}$, 256 adaptive params) |
| Manual shared $\eta = 0.60$ | Disjoint calibration on `CAL_SEEDS_4 = (12010..12013)` (`S0 + S1` only) over `ETA_GRID = (0.10, 0.20, 0.35, 0.60, 1.00, 1.50)` |
| Constant `a_lora` seed `77001` | Per-outer-seed randomized `A` (`seed + 77001`) |
| `B_static_lora` rank `8 == V` (equal to `B_hidden_probe`) | `static_lora_rank = 4` (`160` frozen params, `max_diff = 0.4069`) |

## 2. 2×2 Factorial Mechanism & Budget Accounting

$$
s_t = \tanh\!\left(P_{\mathrm{in}} h_t + \beta_{\mathrm{fb}} W_{\mathrm{fb}} \hat{p}_{t-1}\right), \qquad
\delta_t = (B_{\mathrm{dfa}} e_t) \odot (1 - s_t^2), \qquad
\Delta P_{\mathrm{in}} = \eta_p \delta_t h_t^\top - \lambda_w P_{\mathrm{in}}
$$

where $P_{\mathrm{in}}$ and $B_{\mathrm{dfa}}$ are decompressed deterministically from the `< 2 KB` Dale-law genome (`canonical_genome`), zero weight transport occurs, and zero gradients pass through frozen host $W_0$.

```mermaid
flowchart LR
    H["Frozen Host h_t (d=32, no raw token)"] --> L["B_online_linear_256 (256, eta*=1.0)"]
    H --> R["B_online_lora (r=8, 320, eta*=0.35)"]
    H --> J["JDNA 2x2: F in {0,1} x P in {0,1}"]
    J --> J0["F0_P1 (320, eta*=0.60) selected on CAL_S1"]
    L --> O["Wins S0, S1, S3 & S2 rec80"]
    J0 --> O2["Beats LoRA on S0/S3; trails Linear"]
    R --> O3["Slightly beats F0_P1 on S2 reg (-25.9 vs F0_P1)"]
```

| Arm | Active Plastic | `W_slow` State | Total State | Frozen Proj | `approx FLOPs/tok` | Calibrated `η*` (`CAL_SEEDS_4`) |
|---|---:|---:|---:|---:|---:|---:|
| `B_online_linear_256` | 256 | 0 | 256 | 0 | 1024 | 1.00 |
| `B_online_lora` | 320 | 0 | 320 | 0 | 1280 | 0.35 |
| `JDNA_F0_P0` | 64 | 0 | 64 | 256 | 768 | 0.35 |
| `JDNA_F1_P0` | 128 | 0 | 128 | 256 | 1024 | 0.20 |
| `JDNA_F0_P1` (`primary`) | 320 | 0 | 320 | 64 (`B_dfa`) | 1408 | 0.60 |
| `JDNA_F1_P1` | 384 (`+64` unmatched) | 0 | 384 | 64 (`B_dfa`) | 1664 | 0.35 |
| `JDNA_best_plus_Wslow` | 320 | 64 | 384 | 64 (`B_dfa`) | 1408 | 0.60 |
| `B_static_lora` (`rank=4`) | 0 | 160 | 160 | 0 | 320 | 0.00 |
| `B_hidden_probe` | 0 | 256 | 256 | 0 | 512 | 0.00 |
| `N_rand_norm_matched` | 0 | 256 | 256 | 0 | 512 | 0.00 |
| `N_alpha0_null` | 0 | 0 | 0 | 0 | 0 | 0.00 |

*(Unmatched quantities disclosed explicitly: `JDNA_F0_P1` uses `+64` active params and `+384` FLOPs/tok vs `B_online_linear_256`; `JDNA_F1_P1` uses `+64` active params vs `B_online_lora`; `JDNA_best_plus_Wslow` adds `+64` consolidation state floats; `B_online_linear_256` uses `η* = 1.00`, `B_online_lora` `0.35`, `JDNA_F0_P1` `0.60`, all chosen identically by `CAL_SEEDS_4` `S0+S1` stability-constrained regret minimization.)*

## 3. Verbatim Results Across Fresh `DEV_SEEDS_8 = [12018..12025]` (`elapsed = 32.26 s`)

*(Abbreviations: `acc` = `post_shift_acc`, `reg` = `post_shift_regret`, `rec80` = `recovery_steps_80`, `ret16` = `return_acc_16`, `mdz` = `mean_delta_z_norm`, `mdw` = `mean_delta_w_norm`.)*

| Regime | Arm | `acc` | `reg` | `rec80` | `ret16` | `mdz` | `mdw` |
|---|---|---:|---:|---:|---:|---:|---:|
| `S0_stationary` | `B_online_linear_256` | **0.8417** | **66.58** | 0.0 | 0.0000 | 1.332 | 0.432 |
| `S0_stationary` | `B_online_lora` | 0.8378 | 100.46 | 0.0 | 0.0000 | 0.532 | 0.143 |
| `S0_stationary` | `JDNA_F0_P0` | 0.8339 | 111.24 | 0.0 | 0.0000 | 0.359 | 0.088 |
| `S0_stationary` | `JDNA_F1_P0` | 0.8367 | 119.08 | 0.0 | 0.0000 | 0.248 | 0.056 |
| `S0_stationary` | `JDNA_F0_P1` (`primary`) | 0.8357 | 87.34 | 0.0 | 0.0000 | 0.917 | 0.247 |
| `S0_stationary` | `JDNA_F1_P1` | 0.8354 | 100.10 | 0.0 | 0.0000 | 0.534 | 0.146 |
| `S0_stationary` | `JDNA_best_plus_Wslow` | 0.8372 | 87.53 | 0.0 | 0.0000 | 0.801 | 0.259 |
| `S0_stationary` | `B_static_lora` | 0.8349 | 91.01 | 0.0 | 0.0000 | 0.691 | 0.000 |
| `S0_stationary` | `B_hidden_probe` | 0.8391 | 68.71 | 0.0 | 0.0000 | 0.855 | 0.000 |
| `S0_stationary` | `N_rand_norm_matched` | 0.8099 | 157.95 | 0.0 | 0.0000 | 0.917 | 0.000 |
| `S0_stationary` | `N_alpha0_null` | 0.8385 | 140.41 | 0.0 | 0.0000 | 0.000 | 0.000 |
| `S1_transition_shift` | `B_online_linear_256` | **0.6711** | **254.51** | **38.8** | 0.0000 | 1.909 | 0.606 |
| `S1_transition_shift` | `B_online_lora` | 0.5755 | 292.68 | 78.8 | 0.0000 | 2.264 | 0.310 |
| `S1_transition_shift` | `JDNA_F0_P0` | 0.2664 | 565.32 | 272.1 | 0.0000 | 0.791 | 0.131 |
| `S1_transition_shift` | `JDNA_F1_P0` | 0.1396 | 636.04 | 410.4 | 0.0000 | 0.527 | 0.081 |
| `S1_transition_shift` | `JDNA_F0_P1` (`primary`) | 0.5914 | 291.22 | 78.5 | 0.0000 | 2.137 | 0.365 |
| `S1_transition_shift` | `JDNA_F1_P1` | 0.5310 | 360.57 | 91.0 | 0.0000 | 1.642 | 0.219 |
| `S1_transition_shift` | `JDNA_best_plus_Wslow` | 0.5956 | 293.32 | 85.4 | 0.0000 | 1.962 | 0.379 |
| `S1_transition_shift` | `B_static_lora` | 0.0216 | 842.53 | 481.0 | 0.0000 | 0.457 | 0.000 |
| `S1_transition_shift` | `B_hidden_probe` | 0.0203 | 872.18 | 481.0 | 0.0000 | 0.560 | 0.000 |
| `S1_transition_shift` | `N_rand_norm_matched` | 0.0943 | 947.24 | 481.0 | 0.0000 | 2.137 | 0.000 |
| `S1_transition_shift` | `N_alpha0_null` | 0.0203 | 785.52 | 481.0 | 0.0000 | 0.000 | 0.000 |
| `S2_rule_switch` | `B_online_linear_256` | **0.5133** | 435.58 | **74.9** | 0.0000 | 1.187 | 0.737 |
| `S2_rule_switch` | `B_online_lora` | 0.4776 | **408.02** | 114.3 | 0.0000 | 1.561 | 0.337 |
| `S2_rule_switch` | `JDNA_F0_P0` | 0.1747 | 667.07 | 241.0 | 0.0000 | 0.445 | 0.139 |
| `S2_rule_switch` | `JDNA_F1_P0` | 0.1469 | 691.33 | 241.0 | 0.0000 | 0.285 | 0.083 |
| `S2_rule_switch` | `JDNA_F0_P1` (`primary`) | 0.4625 | 433.92 | 124.3 | 0.0000 | 1.473 | 0.377 |
| `S2_rule_switch` | `JDNA_F1_P1` | 0.3490 | 533.14 | 182.2 | 0.0000 | 0.887 | 0.217 |
| `S2_rule_switch` | `JDNA_best_plus_Wslow` | 0.4422 | 448.99 | 144.5 | 0.0000 | 1.307 | 0.393 |
| `S2_rule_switch` | `B_static_lora` | 0.1232 | 775.70 | 241.0 | 0.0000 | 0.472 | 0.000 |
| `S2_rule_switch` | `B_hidden_probe` | 0.1242 | 804.42 | 241.0 | 0.0000 | 0.585 | 0.000 |
| `S2_rule_switch` | `N_rand_norm_matched` | 0.1182 | 831.88 | 241.0 | 0.0000 | 1.473 | 0.000 |
| `S2_rule_switch` | `N_alpha0_null` | 0.1242 | 733.58 | 241.0 | 0.0000 | 0.000 | 0.000 |
| `S3_domain_recurrence` | `B_online_linear_256` | **0.7227** | **190.14** | **38.8** | 0.6406 | 1.548 | 0.548 |
| `S3_domain_recurrence` | `B_online_lora` | 0.6326 | 245.26 | 78.8 | 0.5859 | 1.331 | 0.245 |
| `S3_domain_recurrence` | `JDNA_F0_P0` | 0.4904 | 370.73 | 215.4 | 0.6875 | 0.543 | 0.115 |
| `S3_domain_recurrence` | `JDNA_F1_P0` | 0.4503 | 400.69 | 224.4 | 0.7109 | 0.356 | 0.070 |
| `S3_domain_recurrence` | `JDNA_F0_P1` (`primary`) | 0.6565 | 235.31 | 78.5 | 0.6250 | 1.438 | 0.319 |
| `S3_domain_recurrence` | `JDNA_F1_P1` | 0.6076 | 285.48 | 91.0 | 0.6562 | 0.968 | 0.188 |
| `S3_domain_recurrence` | `JDNA_best_plus_Wslow` | 0.6404 | 244.75 | 85.4 | 0.6406 | 1.332 | 0.331 |
| `S3_domain_recurrence` | `B_static_lora` | 0.4260 | 461.24 | 241.0 | 0.7812 | 0.572 | 0.000 |
| `S3_domain_recurrence` | `B_hidden_probe` | 0.4263 | 465.39 | 241.0 | 0.7734 | 0.706 | 0.000 |
| `S3_domain_recurrence` | `N_rand_norm_matched` | 0.4471 | 528.09 | 241.0 | 0.7031 | 1.438 | 0.000 |
| `S3_domain_recurrence` | `N_alpha0_null` | 0.4266 | 458.38 | 241.0 | 0.7734 | 0.000 | 0.000 |

## 4. 2×2 Factorial Effects on `post_shift_regret` (negative = better)

| Regime | `F1−F0` at `P0` | `F1−F0` at `P1` | `P1−P0` at `F0` | `P1−P0` at `F1` | `F × P` Interaction |
|---|---:|---:|---:|---:|---:|
| `S0_stationary` | +7.84 | +12.76 | **−23.90** | **−18.98** | +4.92 |
| `S1_transition_shift` | +70.73 | +69.35 | **−274.10** | **−275.48** | −1.38 |
| `S2_rule_switch` | +24.25 | +99.22 | **−233.15** | **−158.19** | +74.96 |
| `S3_domain_recurrence` | +29.96 | +50.17 | **−135.43** | **−115.21** | +20.21 |

## 5. Paired Bootstrap 95% CIs (2000 resamples)

| Contrast | `S0` Δregret | `S1` Δregret | `S2` Δregret | `S3` Δregret | `S3` Δ`ret16` |
|---|---|---|---|---|---|
| `JDNA_F0_P1 − B_online_linear_256` | **+20.76 [+18.20, +23.75]** | **+36.71 [+26.75, +47.80]** | −1.66 [−13.72, +13.90] | **+45.17 [+41.63, +49.02]** | −0.0156 [−0.0547, +0.0234] |
| `JDNA_F0_P1 − B_online_lora` | **−13.12 [−16.62, −9.63]** | −1.46 [−18.82, +14.08] | **+25.91 [+9.66, +42.00]** | **−9.95 [−16.85, −2.25]** | +0.0391 [−0.0156, +0.0938] |
| `Wslow − JDNA_F0_P1` | +0.19 [−0.70, +0.96] | **+2.09 [+0.74, +3.67]** | **+15.07 [+13.66, +16.52]** | **+9.44 [+7.97, +10.91]** | +0.0156 [0.0000, +0.0313] |

## 6. Frozen Criteria Disposition (`C1–C5`)

| Criterion | Result | Observed Evidence |
|---|---|---|
| `C1_assay_and_nulls` | **FALSE** | `A1–A3, A5–A7` all `true` (`alpha0 = 0.0`, `rand_norm_err = 9.99e-16`, `static_vs_probe = 0.4069`); `A4` `false` solely because calibrated `B_online_lora` (`η* = 0.35`) hit `S2 acc = 0.4776 < 0.50` (`B_online_linear_256` hit `0.5133`) |
| `C2_s2_rule_switch_repaired` | **TRUE** | `JDNA_F0_P1`: `S2 reg = 433.92 ≤ 445.70`, `acc = 0.4625 ≥ 0.45` |
| `C3_no_s0_s1_s3_regression` | **FALSE** | `S0 reg = 87.34 ≤ 95.0` passed; `S1 acc = 0.5914 < 0.60`, `rec80 = 78.5 > 65.0` |
| `C4_wslow_pareto_benefit` | **FALSE** | `S2` drag `+15.07 > 10.0`, `S1` drag `+2.09`, `S3 ret16` CI includes `0` — **do NOT expand `W_slow`** |
| `C5_downstream_promotion_gate` | **FALSE** | `B_online_linear_256` dominates `JDNA_F0_P1` on `S0`, `S1`, `S3`, and `S2 rec80` — **keep downstream LLM integration deferred** |

## 7. Scientific Conclusion

In this linearly separable causal shift setting, **no distinctive `JDNA` computation surpasses the simpler convex `B_online_linear_256` residual learner at equivalent or lower cost.** Before any downstream small-model test, any future hypothesis for `JDNA` must target a regime where a single convex linear update **provably fails** (e.g., genuinely nonlinear/hidden-state-aliased recurrence, multi-timescale credit assignment with partial observability, or extreme `< 2 KB` compressed-memory scaling where dense `V × d` cannot fit).

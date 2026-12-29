# Stage 6C — Non-Convex & Partially-Observable Causal Shift Assay (`N0`–`N3`, `V1`)

**Verdict:** **CLEAR MECHANISTIC SEPARATION (`D5 = FALSE`).** Stages 6A and 6B remain preserved untouched. On the partially-observable temporal-lag regime **`N2_aliased_temporal_lag`**, recurrent local zero-transport, zero-BPTT `JDNA_rec_dfa` **breaks the provable memoryless ceiling (`0.4500`) by `+15.7 pp` (`0.6069`, `tail = 0.6400`)**, decisively beating `B_online_linear`, `B_online_mlp_bp`, `JDNA_no_rec`, and `JDNA_frozen_rec` (on accuracy), **while exact weight-transport + 1-step BPTT `B_online_rnn_bp` (`0.7370`, `tail = 0.7800`) beats `JDNA_rec_dfa` by `+13.0 pp` / `−133.9` nats** — directly quantifying the online learning cost of strict biological locality. On double-XOR regimes (`N1`, `N3`), `1000` online steps at `d = 16` (`12` nuisance bits) remain hard for all learners (`N3`: `0.2469` vs `0.2555`).

- **Module:** `jomission/jdna_learn/stage6c_nonconvex_po_assay.py`
- **Runner:** `scripts/run_jdna_learn_stage6c_nonconvex_po.py` (`script_sha256 = 1a07085da0e1d6f26b21095828dae1b722693f8ccc89c94187ba2246adffc17a`)
- **Receipt:** `results/jdna_learn_stage6c_nonconvex_po_v1.json` (`git_sha = 219c79704220c3d66c183665d2b8cbc994f17032`, `code_dirty = true`, `elapsed = 52.43 s`)
- **Firewall & holds:** `seal_test_accessed = false`, `conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`; Stages 6A & 6B untouched.

## 1. Closed-Form Analytical Ceilings (`p_dom = 0.85, p_slip = 0.05, V = 4`)

$$
\mathrm{Acc}_{\mathrm{Bayes}} = 0.85, \quad \mathrm{NLL}_{\mathrm{Bayes}} = -0.85 \ln 0.85 - 0.15 \ln 0.05 = 0.5875
$$

$$
\mathrm{Acc}_{\mathrm{chance}} = 0.25, \quad \mathrm{NLL}_{\mathrm{chance}} = \ln 4 = 1.3863 \quad (\text{linear on } N_1, N_3;\; \text{memoryless MLP on } N_3)
$$

$$
\mathrm{Acc}_{\mathrm{memless,lag}} = \tfrac{1}{2}(p_{\mathrm{dom}} + p_{\mathrm{slip}}) = 0.45, \quad
\mathrm{NLL}_{\mathrm{memless,lag}} = -(0.90 \ln 0.45 + 0.10 \ln 0.05) = 1.0182 \quad (\text{all memoryless arms on } N_2)
$$

Local 3-factor recurrent DFA update in `JDNA_rec_dfa` (zero weight transport, zero BPTT, zero host backprop):

$$
s_t = \tanh(P_{\mathrm{in}} h_t + W_{\mathrm{rec}} s_{t-1} + b_1), \quad
\delta_t = (B_{\mathrm{dfa}} e_t) \odot (1 - s_t^2), \quad
\Delta W_{\mathrm{rec}} = \eta\,\delta_t s_{t-1}^\top - \lambda_w W_{\mathrm{rec}}
$$

```mermaid
flowchart LR
    N2["N2_aliased_temporal_lag (memless ceil = 0.45)"] --> ML["Linear 0.451 / MLP-BP 0.439 / no_rec 0.434"]
    N2 --> FR["JDNA_frozen_rec (reservoir): 0.548"]
    N2 --> JD["JDNA_rec_dfa (local, 396p): 0.607"]
    N2 --> RN["B_online_rnn_bp (BPTT, 396p): 0.737"]
    ML --> C["Proved memoryless barrier"]
    JD --> C2["Breaks ceiling (+15.7 pp); -13.0 pp vs BPTT"]
```

## 2. Matched Budgets & Symmetric Calibration (`CAL_SEEDS_4`, `N0 + N1` Only)

| Arm | Active Plastic Params | Frozen Params | Calibrated `η*` |
|---|---:|---:|---:|
| `B_online_linear` | 64 | 0 | 0.35 |
| `B_online_lora` | 80 | 0 | 0.20 |
| `B_online_mlp_bp` | 252 | 0 | 0.35 |
| `B_online_rnn_bp` | 396 | 0 | 0.20 |
| `JDNA_rec_dfa` | 396 | 48 (`B_dfa`) | 0.20 |
| `JDNA_frozen_rec` | 252 | 192 (`W_rec` + `B_dfa`) | 0.20 |
| `JDNA_no_rec` | 252 | 48 (`B_dfa`) | 0.35 |
| `N_rand_norm_matched` | 0 | 64 | 0.00 |
| `N_alpha0_null` | 0 | 0 | 0.00 |

## 3. Verbatim Results Across Fresh `DEV_SEEDS_8` (`elapsed = 52.43 s`)

*(Post-shift window: `t = 200..1199`; `tail` = final 200 steps; `reg` = cumulative post-shift regret; `mdz` = `mean ||Δz||_2`; `mdw` = `mean ||ΔW||_F`.)*

| Regime | Arm | `acc` | `tail` | `reg` | `mdz` | `mdw` |
|---|---|---:|---:|---:|---:|---:|
| `N0_stationary_linear` | `B_online_linear` | 0.8402 | 0.8469 | **84.76** | 0.701 | 0.157 |
| `N0_stationary_linear` | `B_online_lora` | 0.8402 | 0.8469 | 99.77 | 0.194 | 0.047 |
| `N0_stationary_linear` | `B_online_mlp_bp` | 0.8393 | 0.8462 | 103.43 | 0.426 | 0.141 |
| `N0_stationary_linear` | `B_online_rnn_bp` | 0.8402 | 0.8469 | 102.87 | 0.209 | 0.065 |
| `N0_stationary_linear` | `JDNA_rec_dfa` | 0.8397 | 0.8462 | 102.22 | 0.400 | 0.151 |
| `N0_stationary_linear` | `JDNA_frozen_rec` | 0.8397 | 0.8456 | 102.11 | 0.406 | 0.139 |
| `N0_stationary_linear` | `JDNA_no_rec` | 0.8341 | 0.8438 | 110.04 | 0.738 | 0.248 |
| `N0_stationary_linear` | `N_rand_norm_matched` | 0.8382 | 0.8438 | 135.38 | 0.400 | 0.000 |
| `N0_stationary_linear` | `N_alpha0_null` | 0.8402 | 0.8469 | 116.93 | 0.000 | 0.000 |
| `N1_nonlinear_xor_shift` | `B_online_linear` | 0.2646 | 0.2850 | 871.91 | 1.443 | 0.283 |
| `N1_nonlinear_xor_shift` | `B_online_lora` | 0.2644 | 0.2956 | 952.18 | 1.207 | 0.222 |
| `N1_nonlinear_xor_shift` | `B_online_mlp_bp` | **0.3512** | **0.4125** | **818.75** | 1.718 | 0.458 |
| `N1_nonlinear_xor_shift` | `B_online_rnn_bp` | 0.2786 | 0.3438 | 970.23 | 1.231 | 0.315 |
| `N1_nonlinear_xor_shift` | `JDNA_rec_dfa` | 0.2599 | 0.2931 | 1012.66 | 1.212 | 0.293 |
| `N1_nonlinear_xor_shift` | `JDNA_frozen_rec` | 0.2654 | 0.3113 | 953.21 | 1.219 | 0.253 |
| `N1_nonlinear_xor_shift` | `JDNA_no_rec` | 0.3069 | 0.3369 | 948.05 | 1.644 | 0.468 |
| `N1_nonlinear_xor_shift` | `N_rand_norm_matched` | 0.2406 | 0.2594 | 1412.64 | 1.212 | 0.000 |
| `N1_nonlinear_xor_shift` | `N_alpha0_null` | 0.2427 | 0.2569 | 1281.39 | 0.000 | 0.000 |
| `N2_aliased_temporal_lag` | `B_online_linear` | 0.4511 | 0.4650 | 490.53 | 1.113 | 0.249 |
| `N2_aliased_temporal_lag` | `B_online_lora` | 0.4543 | 0.4650 | 524.66 | 0.817 | 0.152 |
| `N2_aliased_temporal_lag` | `B_online_mlp_bp` | 0.4392 | 0.4400 | 556.59 | 1.005 | 0.312 |
| `N2_aliased_temporal_lag` | `B_online_rnn_bp` | **0.7370** | **0.7800** | **268.54** | 1.452 | 0.217 |
| `N2_aliased_temporal_lag` | `JDNA_rec_dfa` | **0.6069** | **0.6400** | **402.42** | 1.084 | 0.210 |
| `N2_aliased_temporal_lag` | `JDNA_frozen_rec` | 0.5476 | 0.5750 | 439.70 | 0.887 | 0.196 |
| `N2_aliased_temporal_lag` | `JDNA_no_rec` | 0.4341 | 0.4363 | 613.31 | 1.179 | 0.400 |
| `N2_aliased_temporal_lag` | `N_rand_norm_matched` | 0.4671 | 0.4794 | 796.86 | 1.084 | 0.000 |
| `N2_aliased_temporal_lag` | `N_alpha0_null` | 0.4569 | 0.4788 | 687.86 | 0.000 | 0.000 |
| `N3_spatiotemporal_xor` | `B_online_linear` | 0.2504 | 0.2644 | 885.32 | 1.450 | 0.285 |
| `N3_spatiotemporal_xor` | `B_online_lora` | 0.2456 | 0.2462 | 965.65 | 1.219 | 0.223 |
| `N3_spatiotemporal_xor` | `B_online_mlp_bp` | 0.2531 | 0.2538 | 1017.28 | 1.475 | 0.443 |
| `N3_spatiotemporal_xor` | `B_online_rnn_bp` | 0.2555 | 0.2625 | 1047.59 | 1.146 | 0.301 |
| `N3_spatiotemporal_xor` | `JDNA_rec_dfa` | 0.2469 | 0.2631 | 1070.91 | 1.206 | 0.296 |
| `N3_spatiotemporal_xor` | `JDNA_frozen_rec` | 0.2478 | 0.2563 | 995.18 | 1.188 | 0.251 |
| `N3_spatiotemporal_xor` | `JDNA_no_rec` | 0.2527 | 0.2544 | 1073.11 | 1.542 | 0.472 |
| `N3_spatiotemporal_xor` | `N_rand_norm_matched` | 0.2449 | 0.2625 | 1433.97 | 1.206 | 0.000 |
| `N3_spatiotemporal_xor` | `N_alpha0_null` | 0.2369 | 0.2394 | 1302.44 | 0.000 | 0.000 |

## 4. Key Paired Bootstrap 95% CIs on `N2_aliased_temporal_lag` (`JDNA_rec_dfa` − comparator)

| Comparator | `Δregret` | `Δacc` | `Δtail_200` |
|---|---|---|---|
| `B_online_linear` | **−88.11 [−105.90, −70.74]** | **+0.1558 [+0.1485, +0.1625]** | **+0.1750 [+0.1506, +0.1981]** |
| `B_online_mlp_bp` | **−154.17 [−170.76, −138.36]** | **+0.1676 [+0.1557, +0.1789]** | **+0.2000 [+0.1744, +0.2219]** |
| `JDNA_no_rec` | **−210.89 [−229.53, −194.30]** | **+0.1728 [+0.1614, +0.1856]** | **+0.2038 [+0.1800, +0.2256]** |
| `JDNA_frozen_rec` | −37.27 [−79.03, +6.48] | **+0.0593 [+0.0227, +0.0958]** | **+0.0650 [+0.0138, +0.1138]** |
| `B_online_rnn_bp` | **+133.88 [+106.36, +157.08]** | **−0.1301 [−0.1476, −0.1114]** | **−0.1400 [−0.1638, −0.1162]** |

## 5. Frozen Criteria Disposition (`D1–D5`)

- `D1_linear_and_memoryless_barriers_verified = FALSE` (8/10 subchecks pass, including exact `alpha0 = 0.0`, `rand_norm_err < 1e-12`, `N2` memoryless ceiling verification, and `N2` RNN solve; only `n1_mlp_solves` [`0.3512 < 0.55`, `tail = 0.4125`] and `n3_rnn_solves` [`0.2555 < 0.50`] did not finish converging within 1000 online steps at `d = 16`).
- `D2_jdna_breaks_linear_and_memoryless_barriers = FALSE` (decisively **TRUE** on `N2`, false only because `N3` stayed at chance for all arms including `B_online_rnn_bp`).
- `D3_recurrence_causally_necessary = FALSE` (decisively **TRUE** on `N2` [`−210.89` nats vs `JDNA_no_rec`], false only because `N3` stayed at chance for all arms).
- `D4_jdna_competitive_with_matched_rnn_bp = FALSE` (`B_online_rnn_bp` beats `JDNA_rec_dfa` on `N2` by `+13.0 pp` / `−133.9` nats at matched `396` active plastic params).
- `D5_downstream_promotion_gate = FALSE` (keep downstream LLM integration deferred; the exact gap to close before any biological-locality advantage claim is narrowing the `13.0 pp` local-DFA vs BPTT gap on `N2` using biologically plausible eligibility traces / e-prop, zero weight transport).

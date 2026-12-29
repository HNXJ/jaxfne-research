# Stage 6D — Recurrent Credit Assignment (2×2 Spatial × Temporal Factorial) & XOR Solvability Ladder (`V1`)

**Verdict:** **BOTTLENECK ISOLATED (`E1 = TRUE`, `E3 = TRUE`, `E2/E4/E5 = FALSE`).** Stages 6A, 6B, and 6C (including `D1–D5` failures) are preserved untouched. Three decisive findings:

1. **Spatial feedback approximation (`DFA` vs exact `W_out^T`) is NOT the bottleneck:** in the 2×2 Spatial × Temporal factorial, `Sym − DFA` is statistically null on `N2_lag1` (`Δregret = −2.98 [−12.55, +7.12]`, `Δacc = +0.0022 [−0.0066, +0.0111]`), and **`DFA` beats `Sym` on `N2_lag2` accuracy (`Sym − DFA = −0.0208 [−0.0319, −0.0101]`)**.
2. **Naive presynaptic-only eligibility traces ($\epsilon(t) = \beta \epsilon(t-1) + \text{pre}(t)$, $\beta = 0.50$, omitting the recurrent Jacobian) FAIL (`E2 = FALSE`, `E4 = FALSE`):** they severely degrade **both** `Sym` (`0.5899 → 0.4642`, `+205.7` nats on `N2_lag1`) and `DFA` (`0.6004 → 0.4494`, `+273.6` nats on `N2_lag1`), confirming that temporal credit assignment requires the recurrent Jacobian factor (as in full e-prop; Bellec et al., 2020), not merely an exponential moving average of uncorrelated presynaptic inputs.
3. **Explicit lag-memory (`B_lag_buffer_k2`, `192p + 32 buf = 224 floats`) dominates ALL recurrent learners on both `N2_lag1` (`0.7955`, `reg 189.34`, `86.4%` headroom) and `N2_lag2` (`0.7924`, `reg 195.90`, `85.6%` headroom)**, establishing the lower-cost comparator bar for fixed-lag tasks.

- **Module:** `jomission/jdna_learn/stage6d_credit_assignment.py`
- **Runner:** `scripts/run_jdna_learn_stage6d_credit_assignment.py` (`script_sha256 = 8cbb810b298414313647d8ec216e9c617f540c17ea7a7be8195f23dc836a98d9`)
- **Receipt:** `results/jdna_learn_stage6d_credit_assignment_v1.json` (`git_sha = f833fd0ddf20d3c37529e27016ac6695d287ed95`, `code_dirty = true`, `elapsed = 108.62 s`)
- **Literature anchors:** Bellec et al. (2020) eligibility propagation; Lillicrap et al. (2016) feedback alignment; Nøkland (2016) direct feedback alignment. *(The simplified presynaptic-only eligibility trace tested here is a candidate local rule, not a full derivation of e-prop.)*
- **Firewall & holds:** `seal_test_accessed = false`, `conf_seeds_accessed = false`, `empirical_omission_data_accessed = false`; Stages 6A/6B/6C untouched.

## 1. Candidate Eligibility Rule & 2×2 Factorial Design

$$
\epsilon_{ij}(t) = \beta\,\epsilon_{ij}(t-1) + \mathrm{pre}_j(t), \qquad
e_{ij}(t) = \phi'(u_i(t))\,\epsilon_{ij}(t), \qquad
\Delta W_{ij}(t) = \eta\,L_i(t)\,e_{ij}(t) - \lambda_w W_{ij}(t)
$$

where $L(t) = W_{\mathrm{out}}^\top e_t$ (`Sym`) or $L(t) = B_{\mathrm{dfa}} e_t$ (`DFA`), and $\beta = 0$ (`Imm`) vs $\beta = 0.50$ (`Elig`).

```mermaid
flowchart LR
    T["N2_lag1 (Bayes 0.85, memless 0.45)"] --> LB["B_lag_buffer_k2 (224 floats): 0.796"]
    T --> BP["B_online_rnn_bptt1 (396p): 0.731"]
    T --> DI["CA_DFA_Imm (396p, local): 0.600"]
    T --> SI["CA_Sym_Imm (396p, W_out^T): 0.590"]
    T --> SE["CA_Sym_Elig (beta=0.5, no Jac): 0.464"]
    T --> DE["CA_DFA_Elig (beta=0.5, no Jac): 0.449"]
    DI --> F["Spatial gap ~0; Temporal gap dominates"]
```

## 2. Resource Accounting & Symmetric Calibration (`CAL_SEEDS_4`, `N0 + N2_lag1` Only)

| Arm | Active Plastic | Extra State (Elig/Buf) | Total State Floats | Frozen Params | `approx FLOPs/tok` | Calibrated `η*` |
|---|---:|---:|---:|---:|---:|---:|
| `CA_Sym_Imm` | 396 | 0 | 396 | 0 | 1584 | 0.20 |
| `CA_Sym_Elig` | 396 | 348 | 744 | 0 | 2280 | 0.20 |
| `CA_DFA_Imm` | 396 | 0 | 396 | 48 | 1680 | 0.20 |
| `CA_DFA_Elig` | 396 | 348 | 744 | 48 | 2376 | 0.05 |
| `B_online_rnn_bptt1` | 396 | 40 | 436 | 0 | 2376 | 0.20 |
| `B_lag_buffer_k2` | 192 | 32 | 224 | 0 | 768 | 0.35 |
| `JDNA_frozen_rec` | 252 | 0 | 252 | 192 | 1392 | 0.20 |
| `B_online_linear` | 64 | 0 | 64 | 0 | 256 | 0.35 |
| `N_rand_norm_matched` | 0 | 0 | 0 | 64 | 128 | 0.00 |
| `N_alpha0_null` | 0 | 0 | 0 | 0 | 0 | 0.00 |

## 3. Verbatim Results Across Fresh `DEV_SEEDS_8` (`elapsed = 108.62 s`)

| Regime | Arm | `acc` | `tail` | `reg` | `conv60` | `mdz` | `mdw` |
|---|---|---:|---:|---:|---:|---:|---:|
| `N0_stationary_linear` | `CA_Sym_Imm` | 0.8488 | 0.8506 | 108.48 | 50.0 | 0.241 | 0.068 |
| `N0_stationary_linear` | `CA_Sym_Elig` | 0.8486 | 0.8506 | 113.88 | 50.0 | 0.242 | 0.091 |
| `N0_stationary_linear` | `CA_DFA_Imm` | 0.8482 | 0.8500 | 102.43 | 50.0 | 0.446 | 0.147 |
| `N0_stationary_linear` | `CA_DFA_Elig` | 0.8488 | 0.8506 | 122.98 | 50.0 | 0.061 | 0.054 |
| `N0_stationary_linear` | `B_online_rnn_bptt1` | 0.8488 | 0.8506 | 107.94 | 50.0 | 0.250 | 0.070 |
| `N0_stationary_linear` | `B_lag_buffer_k2` | 0.8434 | 0.8456 | 108.79 | 50.0 | 1.010 | 0.273 |
| `N0_stationary_linear` | `JDNA_frozen_rec` | 0.8486 | 0.8506 | 101.33 | 50.0 | 0.451 | 0.135 |
| `N0_stationary_linear` | `B_online_linear` | 0.8488 | 0.8506 | **81.93** | 50.0 | 0.749 | 0.154 |
| `N0_stationary_linear` | `N_rand_norm_matched` | 0.8488 | 0.8506 | 126.41 | 50.0 | 0.061 | 0.000 |
| `N0_stationary_linear` | `N_alpha0_null` | 0.8488 | 0.8506 | 126.25 | 50.0 | 0.000 | 0.000 |
| `N2_lag1` | `CA_Sym_Imm` | 0.5899 | 0.6144 | 451.54 | 145.5 | 1.051 | 0.189 |
| `N2_lag1` | `CA_Sym_Elig` | 0.4642 | 0.4550 | 657.20 | 289.0 | 0.560 | 0.202 |
| `N2_lag1` | `CA_DFA_Imm` | 0.6004 | 0.6344 | 420.57 | 135.0 | 1.070 | 0.207 |
| `N2_lag1` | `CA_DFA_Elig` | 0.4494 | 0.4481 | 694.13 | 386.6 | 0.094 | 0.077 |
| `N2_lag1` | `B_online_rnn_bptt1` | 0.7310 | 0.7844 | 284.88 | 104.0 | 1.474 | 0.222 |
| `N2_lag1` | `B_lag_buffer_k2` | **0.7955** | **0.8194** | **189.34** | **66.1** | 1.632 | 0.307 |
| `N2_lag1` | `JDNA_frozen_rec` | 0.5402 | 0.5513 | 463.13 | 184.9 | 0.888 | 0.198 |
| `N2_lag1` | `B_online_linear` | 0.4527 | 0.4381 | 499.58 | 427.4 | 1.136 | 0.250 |
| `N2_lag1` | `N_rand_norm_matched` | 0.4494 | 0.4481 | 704.11 | 386.6 | 0.094 | 0.000 |
| `N2_lag1` | `N_alpha0_null` | 0.4494 | 0.4481 | 706.49 | 386.6 | 0.000 | 0.000 |
| `N2_lag2` | `CA_Sym_Imm` | 0.4435 | 0.4650 | 561.51 | 627.1 | 0.765 | 0.188 |
| `N2_lag2` | `CA_Sym_Elig` | 0.4422 | 0.4369 | 644.16 | 393.5 | 0.514 | 0.206 |
| `N2_lag2` | `CA_DFA_Imm` | 0.4770 | 0.5094 | 542.15 | 341.5 | 0.864 | 0.229 |
| `N2_lag2` | `CA_DFA_Elig` | 0.4504 | 0.4413 | 678.31 | 444.8 | 0.110 | 0.077 |
| `N2_lag2` | `B_online_rnn_bptt1` | 0.5369 | 0.5569 | 518.78 | 206.1 | 0.969 | 0.254 |
| `N2_lag2` | `B_lag_buffer_k2` | **0.7924** | **0.8156** | **195.90** | **66.6** | 1.614 | 0.311 |
| `N2_lag2` | `JDNA_frozen_rec` | 0.4559 | 0.4631 | 542.22 | 568.5 | 0.836 | 0.211 |
| `N2_lag2` | `B_online_linear` | 0.4369 | 0.4456 | 498.76 | 713.6 | 1.120 | 0.251 |
| `N2_lag2` | `N_rand_norm_matched` | 0.4504 | 0.4413 | 696.95 | 444.8 | 0.110 | 0.000 |
| `N2_lag2` | `N_alpha0_null` | 0.4504 | 0.4413 | 697.63 | 444.8 | 0.000 | 0.000 |

## 4. 2×2 Spatial × Temporal Factorial Contrasts (Paired Bootstrap 95% CIs)

| Regime | Spatial (`Sym − DFA`) `Δreg` | Spatial `Δacc` | Temporal (`Elig − Imm`) `Δreg` | Temporal `Δacc` | Interaction `Δreg` |
|---|---|---|---|---|---|
| `N0_stationary_linear` | −1.53 [−3.36, +0.10] | +0.0002 [0.0000, +0.0004] | **+12.98 [+9.38, +16.30]** | +0.0002 [0.0000, +0.0004] | **−15.14 [−20.26, −9.46]** |
| `N2_lag1` | −2.98 [−12.55, +7.12] | +0.0022 [−0.0066, +0.0111] | **+239.61 [+227.92, +252.43]** | **−0.1383 [−0.1500, −0.1271]** | **−67.89 [−93.92, −43.89]** |
| `N2_lag2` | −7.40 [−22.32, +5.31] | **−0.0208 [−0.0319, −0.0101]** | **+109.40 [+93.17, +124.46]** | **−0.0139 [−0.0301, −0.0005]** | **−53.52 [−80.63, −22.70]** |

*(Key paired contrasts for `CA_DFA_Elig` vs comparators: on `N2_lag1`, `vs CA_DFA_Imm` `Δreg = +273.56 [+254.34, +295.38]`, `Δacc = −0.1510 [−0.1705, −0.1325]`; `vs B_online_rnn_bptt1` `Δreg = +409.25 [+395.01, +424.46]`, `Δacc = −0.2816 [−0.2941, −0.2716]`; `vs B_lag_buffer_k2` `Δreg = +504.78 [+486.67, +527.03]`, `Δacc = −0.3461 [−0.3610, −0.3329]`.)*

## 5. Independent XOR Solvability Ladder (`DEV_SEEDS_4`, `tail_200_acc`)

- **`N1` nuisance sweep (`V=2`, `r_h=16`, `T=2000`):** `nuis=0`: `linear=0.4850`, `mlp_bp=0.6788`; `nuis=4`: `0.4938 / 0.6625`; `nuis=12`: `0.5063 / 0.6025` (monotonic drop `-7.6 pp`, just short of `E5`'s `0.75` and `-10 pp` thresholds).
- **`N3` nuisance sweep (`V=2`, `lag=1`):** `nuis=0`: `linear=0.4888`, `rnn_bptt1=0.4875`; `nuis=4`: `0.5100 / 0.4688`; `nuis=12`: `0.4900 / 0.5038`.
- **`N3` lag sweep (`V=2`, `nuis=0`):** `lag=0`: `linear=0.4850`, `rnn_bptt1=0.6025`, `sym_elig=0.5638`, `dfa_elig=0.5075`; `lag=1`: `0.4888 / 0.4875 / 0.5163 / 0.4975`; `lag=2`: `0.5138 / 0.5188 / 0.5088 / 0.5013`.
- **`N1`/`N3` order sweep (`nuis=0`):** `V=2` `N1`: `mlp_bp=0.6788`, `V=4` `N1`: `0.2563`; `V=2` `N3`: `rnn_bptt1=0.4875`, `V=4` `N3`: `0.2613`.
- **`N3` horizon (`500..4000`) & hidden (`8..24`) sweeps:** `rnn_bptt1` remained `0.4875–0.5525` (`lag=1`), confirming that online single-sample SGD (`η=0.25`) does not reliably break lagged-XOR symmetry without batching/momentum or a true Jacobian eligibility trace.

## 6. Frozen Criteria Disposition (`E1–E5`)

| Criterion | Result | Evidence |
|---|---|---|
| `E1_assay_and_nulls` | **TRUE** | All 7/7 subchecks pass (`alpha0 = 0.0`, `max rand_norm_err = 8.33e-17`, `B_lag_buffer_k2` `0.7955 / 0.7924`, `RNN-BPTT1` `0.7310`) |
| `E2_eligibility_improves_local_dfa` | **FALSE** | Naive presynaptic-only eligibility hurts `CA_DFA` (`N2_lag1`: `+273.56` regret, `−15.1 pp`; `N2_lag2`: `+136.16`, `−2.7 pp`) |
| `E3_spatial_vs_temporal_disentangled` | **TRUE** | Spatial (`Sym − DFA`) is null (`−2.98`) on `N2_lag1` and favors `DFA` on `N2_lag2` acc (`−2.1 pp`); temporal deficit accounts for the gap |
| `E4_locality_gap_narrowed_vs_bptt` | **FALSE** | `CA_DFA_Elig` widened gap to `0.2816` (vs `CA_DFA_Imm` `0.1306`); `CA_DFA_Elig` calibrated to `η* = 0.05` (`mdz = 0.094`, because `η = 0.20` failed `N0` stability at `0.8093`), contributing to the `−67.89` interaction term |
| `E5_xor_positive_control_boundary_established` | **FALSE** | `N1` `nuis=0` reached `0.6788 < 0.75` (`−7.6 pp` drop to `nuis=12`); `N3` `lag=1` stayed `0.4875 < 0.70` |

## 7. Next Technical Target
1. **Replace naive presynaptic-only trace with Jacobian-propagating forward eligibility** (diagonal/local recurrent-Jacobian approximation of true e-prop / RTRL, keeping zero weight transport across layers) and test directly on `N2_lag1` & `N2_lag2` against `B_online_rnn_bptt1` and `B_lag_buffer_k2`.
2. **Keep downstream LLM integration deferred** until a local recurrent learner closes the temporal credit-assignment gap without exceeding simpler delay-buffer cost.

# Stage 5–6 Cross-Stage Closure Synthesis (`jdna-learn`, `V1`)

**Disposition:** **Stage 6E closure (`CLOSE_LOCAL_ELIGIBILITY_BRANCH`) accepted; incremental fixed-DFA and scalar-eligibility optimization is paused.** All Stage 5 (`5A–5C-11`) and Stage 6 (`6A–6E`) implementations, receipts, specs, negative results, and frozen criteria (`D1–D5`, `E1–E5`, `F1–F6`) are preserved immutable. Reopen learning-rule research **only** when a materially distinct mechanistic hypothesis warrants investigation.

- **Sealing lineage (`jaxfne-research@dev`):**
  - `5C-11A/B`: `c0b6d4a0` (`stage5c11a_qwen15b_val4.json`, `stage5c11b_qwen3b_val4.json`)
  - `6A`: `03efa781` (`stage6a_causal_shift_assay_v1.json`)
  - `6B`: `219c7970` (`stage6b_mechanism_dev_v1.json`)
  - `6C`: `f833fd0d` (`stage6c_nonconvex_po_v1.json`)
  - `6D`: `52c5e254` (`stage6d_credit_assignment_v1.json`)
  - `6E`: `a194b4e7` (`stage6e_jacobian_eligibility_v1.json`)
- **Preserved holds:** `SEAL_TEST = [53000..53999]`, `JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` (`UNSIGNED — OWNER-HELD`), and strict empirical omission firewall (`empirical_omission_data_accessed = false`).

```mermaid
flowchart LR
    S5["Stage 5A-5C-11: Passive LLM Bridges"] --> F5["Falsified: Linear Probe & Rand-FB >= xl_surprise"]
    F5 --> S6AB["Stage 6A-6B: Convex Causal Shifts (S0-S3)"]
    S6AB --> F6B["Falsified: W_fb Harmful (8/8), Linear 256 Dominates"]
    F6B --> S6C["Stage 6C: PO Lag N2 (Memless Ceiling 0.45)"]
    S6C --> S6D["Stage 6D: Naive Trace Fails; k2 Buffer 0.796"]
    S6D --> S6E["Stage 6E: DiagJac_Sym +0.941 vs RTRL_DFA -0.186"]
    S6E --> CL["CLOSE_LOCAL_ELIGIBILITY_BRANCH (Paused)"]
```

## 1. Mechanism Classification Across Stages 5–6

### Supported Mechanisms

| Mechanism | Stage | Receipt / Evidence |
|---|---|---|
| Exact zero-harm reversible attachment (`alpha = 0` / `W_fast = 0`) | 5A–6E | `max_abs_vs_host = 0.0` across all Transformer and synthetic CPU/GPU stages |
| Baseline action-conditioned calibration | 5C-3–5C-10 | Drives the bulk of calibration gain (`86.5%` ECE drop on `1.5B` in 5C-3; `78.4%` AURC drop on `3B` in 5C-10B relative to bare baseline), far exceeding bridge increments |
| Depth-dependent epistemic information in hidden states | 5C-10B, 5C-11 | Replicated across `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`, but extracted better by plain linear `B_hidden_probe` than by learned predictive-coding bridges |
| Recurrent state breaking memoryless lag ceilings | 6C | On `N2_aliased_temporal_lag` (`memless = 0.4500`), `JDNA_rec_dfa` hits `0.6069` (`tail 0.6400`), beating `B_online_linear` (`0.4511`), `MLP-BP` (`0.4392`), `JDNA_no_rec` (`0.4341`), and `JDNA_frozen_rec` (`0.5476`) |
| Diagonal recurrent Jacobian propagation **under aligned feedback** | 6E | `DiagJac_Sym` retains `cos = +0.9410` (norm ratio `0.9079`) vs `RTRL_Exact` on dense Dale `W_rec` (matching `B_online_rnn_bptt1` at `+0.9395`), and matches `RTRL_Exact` to `0.000e+00` on diagonal `W_rec` |
| Diagnostic control suite (3-control gate, FD check, norm-matched updates) | 5C-11–6E | Cleanly separated algorithmic effects from shortcuts (`6A`), step-size confounds (`6D`), and zero-init symmetry breaking (`6E`) |

### Falsified Mechanisms

| Mechanism | Stage | Receipt / Evidence |
|---|---|---|
| Distinctive passive `xl_surprise` value | 5C-11 | `B_hidden_probe` beats `N_xl_learned_multi` in `4/4` (model × dataset) cells; norm-matched `N_xl_rand_fb_multi` beats `N_xl_learned_multi` in `4/4` point estimates; exact `fb0 = 0.5000` |
| Universal fixed `22% → 97%` depth law | 5C-10B, 5C-11 | Epistemic polarity varies across depth; fixed early-to-late bridge does not outperform multi-depth linear probes |
| Predictive feedback `W_fb` on convex online shifts (post-leak removal) | 6B | Removing Stage 6A's raw-token shortcut flips internal `W_fb` harmful in `8/8` factorial cells (`+7.84` to `+99.22` nats regret) |
| `W_slow` consolidation on the adaptation–retention Pareto frontier | 6B | `C4 = FALSE` (`S2` regret `+15.07`); convex `B_online_linear_256` (`256` params, `1024` FLOPs/tok) dominates both `JDNA_F0_P1` and `B_online_lora` |
| Naive presynaptic-only eligibility traces (no recurrent Jacobian) | 6D | `E2 = FALSE`, `E4 = FALSE`: hurts both `Sym` (`0.5899 → 0.4642`, `+205.7` nats) and `DFA` (`0.6004 → 0.4494`, `+273.6` nats) on `N2_lag1` |
| Fixed random Dale `DFA` + diagonal/local Jacobian eligibility vs fixed buffers | 6E | `F3 = FALSE`, `F5 = FALSE` → `CLOSE_LOCAL_ELIGIBILITY_BRANCH`: `RTRL_DFA` breaks alignment (`cos = −0.1861`), `DiagJac_DFA` (`cos = −0.0523`) beats `CA_DFA_Imm` in `0/3` primary regimes, and trails `B_lag_buffer_k2` across `R1` (`−0.3535`), `R2` (`−0.0575`), `R3` (`−0.0326`), and `R4` memory-budget (`184 ≤ 224` floats, `−0.0529`) |

### Inconclusive / Open Boundaries (Preserved Explicitly)

| Boundary | Stage | Exact Status |
|---|---|---|
| `VAL4` `UNKNOWN`-prediction confound & locked confirmation banks | 5C-11 | `41/160` (`1.5B`) and `55/160` (`3B`) `UNKNOWN` predictions remain; `SEAL_TEST` and `JDNA_LEARN_CONF_SEEDS_8` remain unexecuted |
| Online single-sample SGD lagged double-XOR (`N1`/`N3`) | 6C, 6D | `N1` (`V=2`) drops `0.6788 → 0.6025` (`nuis = 0..12`); `N3` (`V=2, lag=1`) stays `0.4875–0.5038` (`E5 = FALSE`) |
| `F2 = FALSE` assay caveat on `R3_distractor_latch` / `R4_memory_budget` | 6E | Under `R0+R1`-calibrated `η* = 0.20`, `RTRL_Exact` stalled at `0.5784`/`0.5725` (zero post-hoc retuning); `norm_matched_008` lifts `R3` `RTRL_Exact` to `0.6436` (matching `B_lag_buffer_k2` `0.6413`), while `DiagJac_DFA` (`0.6321`) remains null vs `CA_DFA_Imm` (`0.6230`) |
| Non-DFA credit assignment & explicit modular specialization | Beyond 6E | Learned feedback alignment, predictive-state architectures, and matched-budget modular specialization were not tested in Stages 5–6 and remain outside this closed branch |

## 2. Validated Engineering Lessons (Generalizable Across Programmes)

1. **Mandatory 3-control + simple-baseline gate:** Require every adaptive module to beat (a) exact algebraic `alpha = 0` (`0.0` diff), (b) step-for-step norm-matched random intervention (`rand_norm_err < 1e-12`), (c) a plain linear hidden-state probe, and (d) explicit low-cost baselines (online linear, fixed-window lag buffer, or pooled matched-parameter model).
2. **Hard numerical gradient & identity gate before training:** Verify analytic gradients against central finite differences (`< 1e-7`) and exact reduced special cases (`0.0` / `< 1e-12`) prior to any benchmark execution (`Stage 6E F1`).
3. **Separate rule effects from step-size & symmetry-breaking effects:** Use disjoint calibration seeds (`CAL_SEEDS_4`) plus fixed-`η` and per-step update-norm-matched controls (`norm_matched_008`) so update-magnitude differences never masquerade as credit-assignment gains.
4. **Input-information parity & total-state accounting:** Audit every adapter/feedback pathway for accidental target shortcuts (e.g., Stage 6A's raw-token `W_fb` leak) and count ALL active weights, buffers, and auxiliary traces under matched parameter, token, and compute budgets.
5. **Pre-registered closure rules & anti-Goodhart discipline:** Freeze acceptance criteria before evaluation, preserve every negative and inconclusive receipt verbatim, and close failing branches without post-hoc threshold lowering.

## 3. Reopening Criterion

Keep `jdna-learn` paused on incremental fixed-DFA and scalar-eligibility optimization. Reopen only when a **materially distinct mechanistic hypothesis** (beyond fixed random feedback or scalar presynaptic/diagonal eligibility traces) is formulated with pre-registered falsifiable predictions and matched simple baselines.

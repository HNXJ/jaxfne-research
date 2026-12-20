# Prospectively Frozen Confirmatory Protocol V2: Fixation-GLO (`seed 2026`, UNEXECUTED)

- **Protocol ID:** `FIXATION-GLO-CONFIRMATORY-2026-V2`
- **Status:** **PROSPECTIVELY FROZEN — UNEXECUTED (Conditional Readiness Package; Awaiting Explicit Owner Authorization)**
- **Supersedes (Additively):** `docs/programme/SPEC_FIXATION_GLO_CONFIRMATORY_2026.md` (V1 remains **strictly unmodified** on disk for provenance).
- **Epistemic Scope of Single Held-Out Seed (`seed 2026`):** Executing one held-out seed constitutes an **independent out-of-sample computational check**, NOT broad statistical replication across population realizations.
- **Hard Holds Preserved:**
  - `seed 2026` remains strictly **LOCKED** until explicit owner sign-off.
  - `Fixation-OGLO` and the **omission firewall** (`zero_omissions_verified = true`, `STIMULUS_OMITTED` never present).
  - `Task D3` (non-adjacent distractor-resistant contextual memory) remains **HOLD** (separate research horizon).
  - `k_v = 0.0` on all neural and causal conventional motor arms; `zero_u_ab_oracle_in_pfc = true`; `s_est_free_readout = true`.
  - All inference uses `jomission/fixation_boat/glo_stats.py` (`null_value = 0.5` for ROC-AUC/binary accuracy/proportions; `null_value = 0.0` for paired contrasts/correlations/`d'`/`autocorr`; descriptive metrics report no one-sample `t`-test against `0.0`).
  - No parameter retuning after `seed 2026` execution.

---

## 1. Per-Arm Confirmation Dispositions & V1 → V2 Acceptance-Criteria Diff

| Arm | Proposition | Disposition |
|---|---|---|
| **Arm 1** | Autonomous spiking control & population-covariance mechanism (`k_v = 0.0`) | **Primary GO** (after owner sign-off) |
| **Arm 2** | Stabilized full-288 `V1→V4→PFC` hierarchy & 2nd-order conditional computation (`D1`, `D2_det`) | **Conditional GO** (partial physiological criteria disclosed below) |
| **Arm 3** | Integrated predictive control behavioral utility (`D1`, `D2_80_20`) | **Exploratory / Tightly Bounded** (ceiling `valid_r050 = 1.000`, modest `peak_r` deltas) |
| **Task D3** | Distractor-resistant contextual memory (`p2` uninformative distractor) | **HOLD** (development negative: all neural/RNN arms at chance) |
| **Fixation-OGLO** | Omission-related responses | **HOLD** (firewall intact) |

### Explicit V1 → V2 Criteria Diff (No Threshold Lowering on Identical Propositions)

| Criterion | V1 Threshold (`SPEC_FIXATION_GLO_CONFIRMATORY_2026.md`) | V2 Threshold (`SPEC_FIXATION_GLO_CONFIRMATORY_2026_V2.md`) | Reason |
|---|---|---|---|
| `C4_LeadTonic` `valid_rate` (`n=200`) | `>= 0.90` (`beta=0.50/0.05/d=40ms/d=200ms`), `>= 0.88` (`beta=0.00`), `>= 0.80` (`m=2.0`) | **Identical (`>= 0.90 / 0.88 / 0.80` on `n=200`)** | Preserved verbatim (dev `n=100` gave `m=2.0: 0.785`, Q1 `n=200` gave `0.815`; do not lower threshold). |
| `C4_LT_PostSyn20ms` ripple reduction | Not in V1 | `>= 35%` lower `rms_effort_ripple` vs `C4_LeadTonic`, `\|Δvalid_rate\| <= 0.03` | New Horizon II proposition. |
| `Pop20_IndepNoise` vs `SharedNoise` | Not in V1 | Strictly lower `cov_within_pool`, normalized `rho_corr_mean`, `fano_factor_20ms`, and `rms_effort_ripple` (`p < 0.05`) | New Horizon II covariance proposition. |
| Arm 2 contextual computation | Reduced per-slot `AUC >= 0.70` | Full 288-neuron `V1→V4→PFC`: `PFC_E < 30 Hz`, shift `< 15%`; `D1 AUC_ep2 >= 0.65`; `D2_det M5a AUC_ep12 >= 0.58`, beating `1Step`/`MinRNN`; `1Step`/`Static`/`OnlineReplay` (unpermuted) in `[0.40, 0.60]` | Different proposition (full spiking 288-neuron hierarchy + 2nd-order XOR, not reduced per-slot readout). |
| Arm 3 integrated behavioral utility | Not in V1 | Exploratory: `valid_r050 >= 0.98`; `M5b peak_r < M0/OnlineReplay` on `D1` and `< 1Step` on `D2_80_20` | New exploratory arm. |

---

## 2. Verified Horizon II Development Evidence (`DEV_SEEDS_8 = [2018..2025]`)

1. **Block A — Null-Value Audit (`fixation_glo_null_audit_recomp_v1.json`, `babea75f`, Critic H2-A `ACCEPT`):**
   - `344` audited entries across `preconf_v1`/`stageB_v1`/`stageA_v1`; **`60` material null flips** and **`77` zero-variance sentinel fixes**; all original receipts verified byte-identical via SHA-256.

2. **Block B & P1.1 — Control & Exact Covariance–Variance Decomposition (`fixation_glo_h2_control_dissection_v1.json`, `fixation_glo_h2_cov_decomp_v1.json`, Critic H2-A `ACCEPT`):**
   - Core `N = 100` (`N_pool = 5`, `n_trials_per_seed = 100`, 6 regimes, `k_v = 0.0`): `C4_LeadTonic` `vr = 0.894` (`d200: 0.885`, `rip = 3.194`), `C4_LT_PostSyn20ms` `vr = 0.889` (`rip = 1.726`, `-46%`, `PM = 64.2°`), `C4_LT_PostSyn40ms` `vr = 0.877` (`rip = 1.110`, `-65%`, `PM = 62.2°`), `C4_Original` `vr = 0.587` (`d200: 0.460`).
   - **Exact algebraic decomposition** ($\mathrm{Var}(\sum X_i) = \sum \mathrm{Var}(X_i) + 2\sum_{i<j}\mathrm{Cov}(X_i, X_j)$, `identity_abs_err <= 2.0e-5` in `float32`; **identical after within-trial demeaning**, proving instantaneous burst synchrony rather than trajectory drift):

| Arm (`N_pool`) | Regime | Normalized $\bar{\rho}$ | `cov_frac` (pooled) | `cov_frac` (demeaned) | `t_within_frac` (torque) | `valid_rate` | `ripple` |
|---|---|---:|---:|---:|---:|---:|---:|
| `C4_LeadTonic` (`5`) | `beta=0.50` | `1.000` | `0.800` ($4/5$) | `0.800` | `2.292` | `0.956` | `2.967` |
| `C4_LT_PostSyn20ms` (`5`) | `beta=0.50` | `1.000` | `0.800` ($4/5$) | `0.800` | `2.342` | `0.949` | `1.602` |
| `C4_LT_Pop20` (`20`) | `beta=0.50` | `1.000` | `0.950` ($19/20$) | `0.950` | `3.571` | `0.823` | `2.708` |
| `C4_LT_Pop20_IndepNoise` (`20`) | `beta=0.50` | **`0.052`** | **`0.496`** | **`0.488`** | **`0.979`** | `0.894` | **`1.054`** |
| `C4_LT_Pop20_SharedNoise` (`20`) | `beta=0.50` | `1.000` | `0.950` ($19/20$) | `0.950` | `1.194` | `0.932` | `3.398` |
| `C4_LeadTonic` (`5`) | `d=200ms` | `1.000` | `0.800` ($4/5$) | `0.800` | `1.681` | `0.885` | `3.316` |
| `C4_LT_Pop20` (`20`) | `d=200ms` | `1.000` | `0.950` ($19/20$) | `0.950` | `2.536` | `0.805` | `2.970` |
| `C4_LT_Pop20_IndepNoise` (`20`) | `d=200ms` | **`0.244`** | **`0.822`** | **`0.819`** | `3.022` | **`0.975`** | **`1.387`** |
| `C4_LT_Pop20_SharedNoise` (`20`) | `d=200ms` | `1.000` | `0.950` ($19/20$) | `0.950` | `1.215` | `0.951` | `3.452` |

   - *Methodological note:* In `torque_var_tot`, `t_within_frac > 1` reflects positive within-pool covariance partially cancelled by negative cross-opponent-pool covariance. `u_sig` references unfiltered `C3_RateMatched_LeadTonic` (so `PostSyn20ms` ripple includes filter lag).

3. **Block C — Full-288 Stabilization (`fixation_glo_h2_full288_stabilization_v1.json`, Critic H2-B code/causality `PASS`):**
   - **C1 isolated:** `PASS` (`V1_E=13.09, V4_E=7.79, PFC_E=2.21 Hz`). **C2 static:** `V1_E=13.26, V4_E=9.33, PFC_E=4.49 Hz`, `z ∈ [0.000, 0.333]`, **partial:** `v4_ab_selectivity = 0.308` (`< 0.40`).
   - **C3 plasticity:** `PASS` (`max_shift = 5.89% < 15%`, `AUC2 = 0.781–0.784`). **C3b impulse:** peaks `< 60 Hz` (`V1=8.4, V4=53.3, PFC=58.6 Hz`); recovery `V1=0.05%, V4=0.44%`, **partial:** `PFC = 14.5%` (`> 10%`).
   - **C4 `exact_exp`:** `dt = 2.0 / 1.0 / 0.5 ms` gave `AUC2 = 0.796 / 0.831 / 0.809` (`dt = 2.0 ms`: `n=8, T=240`; `1.0/0.5 ms`: `n=4, T=160`; `PFC_E` declined `4.20 → 2.80 → 2.31 Hz`). Robustness over tested range is demonstrated; formal convergence tolerance relative to Monte Carlo variability is not yet established.
   - **C4 correspondence:** `det_0bit r = +0.833` (`full=0.783, red=0.924`); `sto_80_20 r = +0.796` (`full=0.626, red=0.662, |ΔAUC|=0.035`).

4. **Block D & P1.2 — Contextual Computation & Paired Contrasts (`fixation_glo_h2_contextual_computation_v1.json`, `fixation_glo_h2_contrasts_summary_v1.json`):**
   - *Baseline qualification:* `M2_MinRNN` is an **8-unit fixed-reservoir leaky tanh RNN with online delta linear readout** — outperforming it does **not** establish superiority over recurrent neural networks generally.
   - **D1 (`1st_order_80_20`):** `M5a=0.607 (ep2=0.796)`, `M5b=0.607 (ep2=0.795)`, `Frozen=0.327`, `OnlineReplay` unperm `=0.492` / replayed `=0.691`, `1Step=0.780`, `MinRNN=0.783`.
   - **D2 (`2nd_order_p1p3_xor_det`, `H(p4|p3)=0.976`):** `M5a=0.665`, `M5b=0.633` (`80ms=0.617`), `1Step=0.472`, `MinRNN=0.515`, `Static=0.500`, `OnlineReplay` unperm `=0.504` / replayed `=0.650`, `SufficientTable=0.996`.
     - Paired contrasts (`ep12`): `M5a − 1Step = +0.1930` (`[+0.086, +0.300], p_t=0.00375, p_flip=0.00781`); `M5a − MinRNN = +0.1499` (`[+0.045, +0.255], p_t=0.0116, p_flip=0.0312`); `M5a − OnlineReplay = +0.1617` (`[+0.091, +0.232], p_t=0.000996, p_flip=0.00781`).
   - **D2 (`2nd_order_p1p3_xor_80_20`):** `M5a − 1Step = +0.0972 (p_t=0.00164)`; `M5a − OnlineReplay = +0.0916 (p_t=0.00127)`; `M5a − MinRNN = +0.0554 (p_t=0.0797, ns)`.
   - **D3 (`nonadj_distractor`, HONEST NEGATIVE):** `M5a=0.491, M5b=0.474, MinRNN=0.481`; all contrasts `p >= 0.33`.
   - **D-Int (Exploratory, `C4_LeadTonic`, `g_pred=0.35`, `k_v=0.0`, ceiling `valid_r050=1.000`):**
     - `D1`: `M5b − M0 = -0.00131 (-3.46%, p_t=0.00179)`, `M5b − OnlineReplay = -0.00136 (-3.59%, p_t=0.0237)`, `M5b − 1Step = +0.00260 (+7.66%, p_t=8.05e-5)`.
     - `D2_80_20`: `M5b − M0 = -0.00088 (-2.32%, p_t=0.0126)`, `M5b − 1Step = -0.00141 (-3.68%, p_t=0.000115)`, **`M5b − Frozen = -0.00023 (-0.62%, p_t=0.540, ns)`**, **`M5b − OnlineReplay = -0.00086 (-2.28%, p_t=0.114, ns)`**.

---

## 3. Repository Gate Status Classification (`b012ea63` Pre-Confirmation)

- **Tier-0 Suite (`manifests/test_tiers.json`, 37 files):** **`388 passed` across 35/37 files** (`0` failures in any harness, guard, schema, seal, firewall, or physics test).
  - **16 setup errors** in 2 legacy LANSA-path test files referencing archived paper directories (unrelated to Fixation-GLO): `tests/test_pages_build.py` (7 errors: missing `paper/jomission_lansa_v2/main.pdf`) and `tests/test_series_dashboard.py` (9 errors: missing `paper/jomission_lansa/main.tex`).
- **Non-Tier-0 Historical Failures (5, unchanged, outside Horizon II scope):**
  - `tests/test_fixation_glo_lean_and_ms.py:32` (expects `15` Lean theorems; `FixationGloLean` receipt has `17`).
  - `tests/test_fixation_glo_phase3/4/5/7.py` (missing archived `paper/jomission_fixation_glo_v1/main.pdf`).
- **Fixation-GLO Horizon II Targeted Suite:** `tests/test_harness_guards.py` + `tests/test_fixation_glo_h2.py` + `stageA/B/preconf` → all passing.

---

## 4. Frozen Single-Pass Protocol (`seed 2026`, UNEXECUTED)

1. **Arm 1 — Autonomous Spiking Control & Covariance (`k_v = 0.0`, `n = 200` trials/regime, 6 regimes + `d = 200 ms`):**
   - `C4_LeadTonic` beats `C4_Original` on all 6 regimes with V1 thresholds intact (`>= 0.90` on `beta=0.50/0.05/d=40ms/d=200ms`, `>= 0.88` on `beta=0.00`, `>= 0.80` on `m=2.0`).
   - `C4_LT_PostSyn20ms` reduces `rms_effort_ripple` by `>= 35%` vs `C4_LeadTonic` with `|Δvalid_rate| <= 0.03`.
   - On `beta=0.50` and `d=200ms`, `C4_LT_Pop20_IndepNoise` achieves strictly lower `cov_within_pool`, normalized `rho_corr_mean`, `fano_factor_20ms`, and `rms_effort_ripple` than `C4_LT_Pop20_SharedNoise` (`p < 0.05`).
2. **Arm 2 — Stabilized Full-288 & 2nd-Order Contextual Computation (`s_est`-free, `zero_u_ab_oracle_in_pfc = true`, `dt = 2.0 ms`, `exact_exp`):**
   - Physiological stability: `PFC_E < 30 Hz`, plasticity rate shift `< 15%`.
   - On `D1`: `M5a_Additive_288` / `M5b_Conjunctive_288` achieve `AUC_ep2 >= 0.65` and exceed `M4_Static_288`, `M5_OnlineReplay_288` (unpermuted), and `M5_Frozen_Ep1_288`.
   - On `D2_det`: `M5a_Additive_288` exceeds `M2_Cond_1Step_Tracker` and `M2_MinRNN` (`AUC_ep12 >= 0.58`), while `M2_Cond_1Step_Tracker`, `M4_Static_288`, and `M5_OnlineReplay_288` (scored against **original unpermuted stream labels**, NOT within-epoch permuted labels where trained weights legitimately transfer across trials of the same rule epoch) remain in `[0.40, 0.60]`.
3. **Arm 3 — Integrated Closed-Loop Predictive Control (Exploratory, `k_v = 0.0`, `g_pred = 0.35`, `s_est`-free):**
   - `valid_rate_r050 >= 0.98`; `M5b_Conjunctive_288` achieves lower `peak_r_mean` than `M0_Reactive` and `M5_OnlineReplay_288` on `D1` and lower than `M2_Cond_1Step_Tracker` on `D2_80_20`.

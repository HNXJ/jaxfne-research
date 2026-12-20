# Prospectively Frozen Confirmatory Protocol V2: Fixation-GLO (`seed 2026`, UNEXECUTED)

- **Protocol ID:** `FIXATION-GLO-CONFIRMATORY-2026-V2`
- **Status:** **PROSPECTIVELY FROZEN — UNEXECUTED (Awaiting Explicit Owner Authorization)**
- **Supersedes (Additively):** `docs/programme/SPEC_FIXATION_GLO_CONFIRMATORY_2026.md` (V1 remains **strictly unmodified** on disk for provenance).
- **Hard Holds Preserved:**
  - `seed 2026` remains strictly **LOCKED** until explicit owner sign-off on this protocol.
  - `Fixation-OGLO` and the **omission firewall** (`zero_omissions_verified = true`, `STIMULUS_OMITTED` never present).
  - `k_v = 0.0` on all neural and causal conventional motor arms; `zero_u_ab_oracle_in_pfc = true`; `s_est_free_readout = true`.
  - All statistical inference uses `jomission/fixation_boat/glo_stats.py` (`null_value = 0.5` for ROC-AUC/binary accuracy/proportions; `null_value = 0.0` for paired contrasts/correlations/`d'`/`autocorr`; descriptive metrics report no one-sample `t`-test against `0.0`).
  - No parameter retuning after `seed 2026` execution.

---

## 1. Verified Horizon II Development Evidence (`DEV_SEEDS_8 = [2018..2025]`)

1. **Block A — Null-Value Audit & Recomputation (`fixation_glo_null_audit_recomp_v1.json`, `babea75f`, Critic H2-A `ACCEPT`):**
   - Audited `344` seed-level inference records across `preconf_v1` (`152`), `stageB_v1` (`61`), and `stageA_v1` (`131`) without modifying any original receipt (SHA-256 verified identical).
   - Identified and corrected **`60` material null flips** (`54 roc_auc`, `6 proportion_vs_half`) and **`77` zero-variance sentinel fixes** (`dz = 1e12 → None` where non-null, `0.0` where null).

2. **Block B — Control Mechanism & Spiking-Penalty Dissection (`fixation_glo_h2_control_dissection_v1.json`, Critic H2-A `ACCEPT`):**
   - Core `N = 100` (`N_pool = 5`, `n_trials_per_seed = 100`, `8 × 100 = 800` trials/arm/regime across 6 regimes incl. `d = 200 ms`, `k_v = 0.0`):
     - `C4_LeadTonic`: mean `valid_rate = 0.894` (`d = 200 ms: 0.885`), mean ripple `3.194`, `PM(d = 200 ms) = 67.8°`.
     - `C4_LT_PostSyn20ms`: mean `valid_rate = 0.889` (`d = 200 ms: 0.879`), mean ripple `1.726` (`-46%`), `PM(d = 200 ms) = 64.2°`.
     - `C4_LT_PostSyn40ms`: mean `valid_rate = 0.877` (`d = 200 ms: 0.864`), mean ripple `1.110` (`-65%`), `PM(d = 200 ms) = 62.2°`.
     - `C4_Original`: mean `valid_rate = 0.587` (`d = 200 ms: 0.460`), mean ripple `1.520`, `PM(d = 200 ms) = 30.2°`.
   - **Key mechanistic discovery (2-anchor `N = 200`, `N_pool = 20` covariance control):**
     - Scaling the deterministic motor pool `5 → 20` **failed** to reduce ripple as $1/\sqrt{N}$ (`beta=0.50: 2.967 → 2.708`; `d=200ms: 3.316 → 2.970`) and **degraded** `valid_rate` (`0.956 → 0.823`; `0.885 → 0.805`) because within-pool covariance stayed locked at `cov_within ≈ +0.249` and `fano_factor_20ms` scaled linearly with `N` (`2.64 → 9.34`).
     - Adding matched **independent** subthreshold noise (`C4_LT_Pop20_IndepNoise`) broke synchronous bursting: at `beta=0.50`, `cov_within` fell `20×` (`+0.249 → +0.012`), `fano` fell `7.8×` (`9.47 → 1.22`), `ripple` fell `61%` (`2.708 → 1.054`); at `d=200ms`, `cov_within` fell `4.1×` (`+0.250 → +0.061`), `fano` fell `3.1×` (`9.34 → 3.00`), `ripple` fell `53%` (`2.970 → 1.387`), and `valid_rate` jumped **`+17.0 pp` over `Pop20` (`0.805 → 0.975`)** and **`+9.0 pp` over `C4_LeadTonic` (`0.885 → 0.975`)**.
     - Matched-variance **shared** noise (`C4_LT_Pop20_SharedNoise`) preserved synchrony (`cov_within = +0.253`, `fano = 10.52–11.06`) and exploded ripple (`3.40–3.45`, `Shared − Indep: +2.07 to +2.34, p < 1e-16`).
   - *Methodological qualifications:* `u_sig` in `rip = act - u_sig` references unfiltered `C3_RateMatched_LeadTonic` (includes filter lag for `PostSyn20/40ms`); `cov_within_pool` / `fano_factor_20ms` pool across steady-state snapshots (`st >= 175, st % 10 == 0`).

3. **Block C — Full 288-Neuron `V1→V4→PFC` Stabilization (`fixation_glo_h2_full288_stabilization_v1.json`):**
   - Major cure of Q3 runaway (`PFC = 201 → 62.7 Hz, AUC = 0.49–0.55, r_red = -0.005`):
     - **C1 (Isolated local stability):** `PASS` (`V1_E = 13.09, V4_E = 7.79, PFC_E = 2.21 Hz`, all `PV/SST` physiological).
     - **C2 (Coupled static operating point):** `V1_E = 13.26, V4_E = 9.33, PFC_E = 4.49 Hz` (`PFC < 30 Hz`), `z ∈ [0.000, 0.333]`; *honest partial:* `v4_ab_selectivity = 0.308` (below `0.40` pre-declared target).
     - **C3 (Plasticity stability):** `max_rate_shift = 5.89%` (`< 15%` `PASS` at `lr = 1.00`; `AUC2 = 0.781–0.784`).
     - **C3b (200 ms `+0.30` impulse recovery):** peak `V1 = 8.4, V4 = 53.3, PFC = 58.6 Hz` (all `< 60 Hz` `PASS`); post-`p4` rel err `V1 = 0.05%, V4 = 0.44%, PFC = 14.5%` (*honest partial:* PFC slightly above `10%`).
     - **C4 (`exact_exp` `dt`-invariance):** `dt = 2.0 / 1.0 / 0.5 ms` gave `AUC2 = 0.796 / 0.831 / 0.809` (*honest note:* `dt = 2.0 ms` uses `n = 8, T = 240`, while `1.0 / 0.5 ms` use `n = 4, T = 160`; mean `PFC_E` declines `4.20 → 2.80 → 2.31 Hz` and `z_slow_mean_p4` `0.236 → 0.155 → 0.133` as `dt` shrinks).
     - **C4 (Reduced-to-full correspondence):** `det_0bit r = +0.833` (`full_AUC = 0.783`, `red_AUC = 0.924`); `sto_80_20 r = +0.796` (`full_AUC = 0.626`, `red_AUC = 0.662`, `|ΔAUC| = 0.035 <= 0.08`).

4. **Block D — Contextual Computation & Integrated Control (`fixation_glo_h2_contextual_computation_v1.json`):**
   - **D1 (`1st_order_80_20` positive control, `H(p4|p3) = 0.668`):** `M5a_Additive_288 = 0.607` (`ep2 = 0.796`), `M5b_Conjunctive_288 = 0.607` (`ep2 = 0.795`, `80ms = 0.592 / 0.777`), `M5_Frozen_Ep1_288 = 0.327`, `M5_OnlineReplay_288` unpermuted `= 0.492 (p = 0.608)` / replayed-stream `= 0.691 (p = 2.29e-5)`; baselines: `M2_Cond_1Step_Tracker = 0.780`, `M2_MinRNN = 0.783`.
   - **D2 (`2nd_order_p1p3_xor_det`, `H(p4|p1) = 0.979, H(p4|p3) = 0.976, H(p4|p1,p3) = 0.000`):** **`M5a_Additive_288 = 0.665` (`p = 6.5e-4`)** and **`M5b_Conjunctive_288 = 0.633` (`p = 6.4e-3`, `80ms = 0.617, p = 7.6e-3`)** beat `M2_1DOF` (`0.459`), `M2_Cond_1Step_Tracker` (`0.472`), `M2_MinRNN` (`0.515`), `M4_Static_288` (`0.500`), and `M5_OnlineReplay_288` unpermuted (`0.504, p = 0.882`; replayed-stream `= 0.650, p = 1.23e-3`). Upper bound `M2_Cond_2Step_SufficientTable = 0.996`.
   - **D2 (`2nd_order_p1p3_xor_80_20`):** `M5a_Additive_288 = 0.577` (`p = 0.0125`), `M5b_Conjunctive_288_0ms = 0.547` (`p = 0.196`), `80ms = 0.554` (`p = 0.0675`), vs `1Step = 0.479`, `MinRNN = 0.521`, `M5_OnlineReplay_288` unpermuted `= 0.485` / replayed-stream `= 0.549`, `SufficientTable = 0.774`.
   - **D3 (`nonadj_distractor_p1p3_xor_80_20`, **HONEST NEGATIVE**):** `M5a_Additive_288 = 0.491`, `M5b_Conjunctive_288 = 0.474`, `M2_MinRNN = 0.481`, `M5_OnlineReplay_288` unpermuted `= 0.477` / replayed-stream `= 0.525` — all at chance when `p2` is an uninformative distractor (`H(p4|p2,p3) = 0.944`), whereas oracle-indexed `M2_Cond_2Step_SufficientTable = 0.791`.
   - **Block D-Int (`C4_LeadTonic`, `g_pred = 0.35`, `k_v = 0.0`):** `1st_order` `peak_r`: `M0 = 0.0379` → `1Step = 0.0340`, `M5b = 0.0366`, `Frozen = 0.0385`, `Replay = 0.0379`. `2nd_order_80_20` `peak_r`: `M0 = 0.0379` → `1Step = 0.0384`, `M5b = 0.0370`, `Replay = 0.0378`. All `valid_r050 = 1.000`.

---

## 2. Frozen Single-Pass Confirmatory Protocol (`seed 2026`, UNEXECUTED)

1. **Arm 1 — Autonomous Spiking Control (`k_v = 0.0`, `n = 200` trials/regime, 6 regimes + `d = 200 ms`):**
   - Compare frozen `C4_LeadTonic`, `C4_LT_PostSyn20ms`, `C4_LT_Pop20_IndepNoise`, and `C4_LT_Pop20_SharedNoise` against `C4_Original`, `C3_RateMatched_LeadTonic`, and `C2_InfoMatched_LeadPD`.
   - **Pass criteria:**
     - `C4_LeadTonic` beats `C4_Original` on all 6 regimes (`valid_rate >= 0.75` on `m=2.0`, `>= 0.85` on `beta=0.00` and `d=200ms`).
     - `C4_LT_PostSyn20ms` reduces `rms_effort_ripple` by `>= 35%` vs `C4_LeadTonic` with `|Δvalid_rate| <= 0.03`.
     - On `beta=0.50` and `d=200ms`, `C4_LT_Pop20_IndepNoise` achieves strictly lower `cov_within_pool`, `fano_factor_20ms`, and `rms_effort_ripple` than `C4_LT_Pop20_SharedNoise` (`p < 0.05` across trials/blocks).

2. **Arm 2 — Stabilized Full-288 Hierarchy & 2nd-Order Contextual Computation (`s_est`-free, `zero_u_ab_oracle_in_pfc = true`, `dt = 2.0 ms`, `exact_exp`):**
   - Evaluate `M0_Reactive`, `M1_ConstCarrier`, `M2_1DOF_LeakyTracker`, `M2_Cond_1Step_Tracker`, `M2_Cond_2Step_SufficientTable`, `M2_MinRNN`, `M4_Static_288`, `M5_Frozen_Ep1_288`, `M5_OnlineReplay_288`, `M5a_Additive_288`, and `M5b_Conjunctive_288` (`0 ms` & `80 ms` jitter) on `D1 (1st_order_80_20)` and `D2 (2nd_order_p1p3_xor_det & 80_20)`.
   - **Pass criteria:**
     - Physiological stability: `PFC_E < 30 Hz`, plasticity rate shift `< 15%`.
     - On `D1`: `M5a_Additive_288` / `M5b_Conjunctive_288` achieve `AUC_ep2 >= 0.65` and exceed `M4_Static_288` (`0.50`), `M5_OnlineReplay_288`, and `M5_Frozen_Ep1_288`.
     - On `D2_det`: `M5a_Additive_288` exceeds `M2_Cond_1Step_Tracker` and `M2_MinRNN` (`AUC_ep12 >= 0.58`), while `M2_Cond_1Step_Tracker`, `M4_Static_288`, and `M5_OnlineReplay_288` (scored against the **original unpermuted stream labels** to test temporal alignment, NOT the within-epoch permuted stream labels where fixed trained weights legitimately transfer across trials of the same rule epoch) remain near chance (`0.40 <= AUC <= 0.60`).

3. **Arm 3 — Integrated Closed-Loop Predictive Control (`k_v = 0.0`, `g_pred = 0.35`, `s_est`-free):**
   - Couple strictly causal pre-`p4` predictions on `D1` and `D2_80_20` into `C4_LeadTonic` (and `C4_LT_Pop20_IndepNoise` as secondary sensitivity arm).
   - **Pass criterion:** `M5b_Conjunctive_288` achieves lower `peak_r_mean` than `M0_Reactive` and `M5_OnlineReplay_288` on `D1` and lower than `M2_Cond_1Step_Tracker` on `D2_80_20` with `valid_rate_r050 >= 0.98`.

4. **Explicitly Deferred (NOT claimed for `V2` confirmation):**
   - Non-adjacent distractor gating (`Task D3`, where current `z_slow` lacks selective attention/gating over `p2`).
   - `Fixation-OGLO` and all stimulus-omission experiments (remain strictly locked).

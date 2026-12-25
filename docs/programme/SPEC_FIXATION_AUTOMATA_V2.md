# Fixation Automata Round 2 — Pre-Execution Spec (`v2`)

**Status:** `SEALED_PRE_EXECUTION` (OCMA Automata Round 2, `OPT_A_UNIFIED_FIXATION_V2` selected **`88.25/100`**, `min=84.0`, `0` vetoes; `OPT_B` `58.5` below floor; `OPT_C` hard-vetoed `OWNER_RESERVED_OPTION`).  
**Date:** 2026-12-24 · **Baseline:** `jaxfne-research@dev@c9bec250` (peer `origin/dev@7c078792`) · **Engine:** pinned `jaxfne==0.5.19` (`~/.venvs/jomission0519gpu`)  
**Firewalls:** `empirical_omission_data_accessed = false` · `use_is_stim_flag = false` · Zero trial resets, zero oracle condition labels. Frozen `paper/jomission_fixation_glo_v2_wx/*` (`2f8b1ac9`), sealed v1/Stage-6/Stage-6b receipts, and locked seeds (`1377`, `2018..2042`, `2050..2057`, `3018..3034`, `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`) untouched.

## 1. Formal Theorems (`formal/fixation_glo_lean/FixationGloLean/FixationV2Theorems.lean`)

1. **`FOURGLO-1` (`unigram_cannot_flip_go_rep`):** Unigram context PE cannot exceed baseline on a repeated, more-adapted token (`max 0 (dA - c*pA) <= max 0 (dB - c*pB)`).
2. **`FOURGLO-2` (`transition_predictor_separates_go_rep_and_nov`):** A causal transition predictor assigning `pB > pA, pC` separates both `GO_rep` (`1 - pA > 1 - pB`) and `GO_nov` (`1 - pC > 1 - pB`) simultaneously even when `dA < dB` (V1 pure SSA).
3. **`DMS-1` (`timescale_gap_enables_distractor_gate_and_iti_reset`):** For `k > 0` and `0 < t_d1 < t_iti`, `exp(-k * t_d1) > exp(-k * t_iti)`, allowing a threshold strictly between them to preserve distractor gating across `Delay1` while resetting cleanly across `ITI + FX`.

## 2. Backward-Compatible Shared Engine Upgrades (`jomission/fixation_hierarchy/`)

Both new flags in `Hierarchy7Config` and `simulate_7area_trial_batch` default to **`False`** so legacy v1/Stage-6/Stage-6b callers reproduce identically:
1. **`use_transition_predictor: bool = False`:** Strictly causal online associative transition predictor (`h_prev`, `rep_acc`, `w_pred`, `gpe_trace`, `pred_p_hold`), routing global PE by hierarchy depth `h_k = (k / (K-1))^2` (zero in `V1`, strongest in `FEF/PFC`) and routing `pred_p_hold` into `PFC` feature neurons during blind omission (`gate_omit > 0`).
2. **`use_wm_hierarchy_gate: bool = False`:** Cortical NMDA timescale gradient (`tau_nmda_k = 120 + 560 * h_k` ms, Murray et al. 2014), prefrontal-weighted DA D1 modulation, slow self-limiting WM adaptation `a_wm` (`tau = 1500 ms`), and activity-dependent `FEF/PFC` WTA distractor gating.

## 3. Pre-Registered Benchmarks (`m = 4` Exact Sign-Flip Holm, `n = 8` Seeds)

1. **`Fixation-FourGLO v2`** (`FOURGLO_DEV_SEEDS_8 = [5018..5025]`):
   - Arms: `FG2_A0_UnigramRef` (`use_transition_predictor=False`), `FG2_A1_TransitionPred` (`True`), `FG2_A2_NoSTD_TransitionPred`, `FG2_A3_NoContext_STD`, `FG2_A4_TransitionPred_Aug2x` (`ScaleN=2.0`).
   - Primary `m=4` Holm contrasts: `a1_pure_ssa_v1_lt_0`, `a1_go_rep_pfc_gt_0`, `a1_go_nov_pfc_gt_0`, `a1_minus_a0_go_rep_gain`.
2. **`Fixation-DMS v2`** (`DMS_DEV_SEEDS_8 = [6018..6025]`):
   - Arms: `DMS2_A0_NoNMDA_Clean`, `DMS2_A1_WMGate_Clean`, `DMS2_A2_WMGate_Distractor_DA0p0`, `DMS2_A3_WMGate_Distractor_DA0p5`, `DMS2_A4_WMGate_Distractor_DA1p5`, `DMS2_A5_LegacyNoGate_Distractor_DA0p5`.
   - Reports `roc_auc`, `shuffled_roc_auc`, `delay_decode_acc`, **`switch_trial_acc` (`S_t != S_{t-1}`)**, and DA D1 inverted-U curve (`0.0 -> 0.5 -> 1.5`).
   - Primary `m=4` Holm contrasts: `a3_da0p5_distractor_acc_vs_0p25`, `a3_minus_a5_gate_distractor_gain`, `a3_da0p5_switch_acc_vs_0p25`, `a3_da0p5_minus_a4_da1p5_inverted_u`.
3. **`Fixation-OGLO 7-Area Stage 6c`** (`OGLO_7AREA_DEV_8 = [4050..4057]`):
   - Combines Stage 6b (`first_beat_init=True`, `causal_omit_kernel=True`) with `use_transition_predictor=True` across `SOA = 1.00 / 1.20 / 1.50 s`, blind **identity omission** `O_ident = AAAX - RRRX`, **`dt = 5.0` vs `2.5 ms`** convergence, and **`ScaleN = 2.0`** invariance.
   - Primary `m=4` Holm contrasts: `a3_selectivity_vs_0`, `a3_pfc_o_temp_delay_vs_0`, `a3_pfc_o_ident_vs_0`, `a4_soa1500_o_temp_delay_vs_0`.

All negative, null, or trade-off outcomes will be preserved verbatim without retuning.

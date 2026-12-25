# Pre-Execution Specification: Fixation Automata Round 4 (`DMS-2`, `OGLO-8`, `OGLO-9`)

Status: **FROZEN BEFORE EXECUTION** (dev seeds only; zero locked/retired seeds; zero oracle flags; strict omission firewall).

Baseline: `HNXJ/jaxfne-research@dev@e61aa8c7` (`jaxfne==0.5.19`).

## 1. Hypotheses & Mechanistic Changes (all default `False`)
1. **`use_dms_dynamic_gate` (`DMS-2`):** Replaces static `m_act > 0.14` gating with a continuous causal slow dendritic inhibitory trace `b_gate` (`tau_b = 420 ms`) and onset-latched refractory gating `g_block` (`b_gate >= 0.15` at stimulus onset). After `1000 ms` `ITI + FX`, `b_gate` decays below threshold so `Sample S` enters unobstructed; after `500 ms` `Delay 1`, `b_gate` remains above threshold so non-dominant `Distractor X` is attenuated under D1/D2 modulation (`d2_gate^2 / (1 + hk * (2.5 + 90 * d1_boost) * max(0, m_act - 0.10))`).
2. **`use_stf_aware_omit_v4` (`OGLO-8`, `OGLO-9`):** Extends repetition accumulator decay from `6.0 s` to `9.0 s` with `dt`-invariant omission-window decay `exp(-dt_ms * gate_omit / 250.0)` so `is_high_rep` cleanly separates `p3` from `p4` across `SOA ∈ [1.00, 1.50] s`. Cancels STF-amplified WM perseveration directly against `7.5 * rec_wm + 4.0 * clip(s_nmda, 0, 1.5)` scaled by `-(1 - pred_p_hold_n)`.

## 2. Seeds & Firewalls
- `DMS_DEV_SEEDS_8 = [6018..6025]` (`[6027..6034]` locked)
- `OGLO_7AREA_DEV_8 = [4050..4057]` (`[4027..4034]` locked)
- `GLO_7AREA_DEV_8 = [2060..2067]`
- `FOURGLO_DEV_SEEDS_8 = [5018..5025]` (`[5027..5034]` locked)
- `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets.

## 3. Pre-Registered Arm Tables & `m = 4` Exact Sign-Flip Holm Contrasts

### A. Fixation-DMS v4 (`results/fixation_dms/fixation_dms_v4.json`)
Arms (7): `DMS4_A0_NoNMDA_Clean`, `DMS4_A1_DynGate_Clean`, `DMS4_A2_DynGate_Dist_DA0p0`, `DMS4_A3_DynGate_Dist_DA0p5`, `DMS4_A4_DynGate_Dist_DA1p5`, `DMS4_A5_Legacy_Dist_DA0p5`, `DMS4_A6_Aug2x_Dist_DA0p5` (`scale_n = 2.0`).

`m = 4` Holm contrasts:
1. `a1_clean_acc_vs_0p25`
2. `a3_da0p5_dist_acc_vs_0p25`
3. `a3_minus_a5_dyngate_gain`
4. `a3_da0p5_minus_a4_da1p5`

Secondary: `a3_da0p5_minus_a2_da0p0`, `aug2x_acc_diff`, `switch_trial_acc_mean`, `shuffled_roc_auc_mean`, `pfc_mean_e_hz`.

### B. Fixation-OGLO 7-Area Stage 6e (`results/fixation_oglo/fixation_oglo_7area_stage6e_v1.json`)
Base config: `n_feat=2, use_std=True, use_nmda=True, use_stf=True, use_context_pe=True, use_transition_predictor=True, use_dual_pathway_pe=True, use_dms_dynamic_gate=True, use_stf_aware_omit_v4=True`.

Arms (5): `A7_S6E_A2_SOA1000`, `A7_S6E_A3_SOA1200`, `A7_S6E_A4_SOA1500`, `A7_S6E_A5_Aug2x_SOA1200` (`scale_n = 2.0`), `A7_S6E_A6_DT2p5_SOA1200` (`dt_ms = 2.5`).

`m = 4` Holm contrasts:
1. `a3_selectivity_vs_0`
2. `a3_pfc_o_temp_delay_vs_0`
3. `a3_pfc_o_ident_vs_0`
4. `a4_soa1500_o_ident_vs_0`

### C. Unified Single-Network Cross-Task Parity v3 (`results/fixation_boat/fixation_unified_parity_v3.json`)
ONE frozen `Hierarchy7Config`: `dt_ms=5.0, v1_ms_scale=1.35, v1_ss_scale=1.60, use_std=True, use_nmda=True, use_stf=True, use_context_pe=True, use_transition_predictor=True, use_wm_hierarchy_gate=False, use_dual_pathway_pe=True, use_dms_calibrated_gate=False, use_omit_persev_cancel=False, use_dms_dynamic_gate=True, use_stf_aware_omit_v4=True`.

Evaluated identically across `GLO_7area`, `FourGLO`, `DMS` (`clean` + `distractor DA=0.5`), and `OGLO_7area_SOA1200`.

## 4. Formal Verification
Lean 4.28.0 (`formal/fixation_glo_lean/FixationGloLean/FixationV4Theorems.lean`):
- `dynamic_silence_gate_separates_distractor_from_sample` (`DMS-2`)
- `soa_robust_high_rep_window` (`OGLO-8`)
- `stf_aware_omission_cancels_wm_perseveration` (`OGLO-9`)
Total: `45/45` theorems, zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only.

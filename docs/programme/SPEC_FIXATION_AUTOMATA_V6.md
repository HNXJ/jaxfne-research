# Pre-Execution Specification: Fixation Automata Round 6 (`DMS-5..6`)

Status: **FROZEN BEFORE EXECUTION** (dev seeds only; zero locked/retired seeds; zero oracle flags; strict omission firewall).

Baseline: `HNXJ/jaxfne-research@dev@717a9b81` (`jaxfne==0.5.19`).

## 1. Hypothesis & Mechanistic Change (`use_subcritical_gate_v6: bool = False`)
- Replaces `is_dom` margin `0.04 → 0.015` when `use_subcritical_gate_v6=True`.
- Engages `gate_ff_v6 = clip((d2_gate ** 2) / (1.0 + hk * (25.0 + 1200.0 * d1_boost) * max(0.0, m_act - 0.01)), 0.01, 1.0)` when `use_subcritical_gate_v6 & use_dms_dyn & use_nmda & (g_block_n > 0.5) & (~is_dom_eff)`.
- Eliminates Round 5's `max(0, m_act - 0.10)` dead-zone at the subcritical `s_nmda ≈ 0.10–0.13` operating point while keeping `g_block = 0.0` open after `1000 ms` `ITI + FX` and preserving the D1/D2 inverted-U (`DA = 0.5` sharpest suppression vs `DA = 0.0` and `DA = 1.5`).

## 2. Seeds & Firewalls
- `DMS_DEV_SEEDS_8 = [6018..6025]` (`[6027..6034]` locked)
- `OGLO_7AREA_DEV_8 = [4050..4057]` (`OGLO5_CONF_SEEDS_8 = [4027..4034]` locked)
- `GLO_7AREA_DEV_8 = [2060..2067]`
- `FOURGLO_DEV_SEEDS_8 = [5018..5025]` (`[5027..5034]` locked)
- `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets.

## 3. Pre-Registered Arm Tables & `m = 4` Directional Holm Contrasts

### A. Fixation-DMS v6 (`results/fixation_dms/fixation_dms_v6.json`)
Arms (7): `DMS6_A0_NoNMDA_Clean`, `DMS6_A1_DynGate_Clean`, `DMS6_A2_DynGate_Dist_DA0p0`, `DMS6_A3_DynGate_Dist_DA0p5`, `DMS6_A4_DynGate_Dist_DA1p5`, `DMS6_A5_Legacy_Dist_DA0p5` (`use_dms_dynamic_gate=False, use_subcritical_wm_v5=False, use_subcritical_gate_v6=False`), `DMS6_A6_Aug2x_Dist_DA0p5` (`scale_n = 2.0`).

`m = 4` directional Holm contrasts (`all_m4_positive_and_holm_lt_0p05`):
1. `a1_clean_acc_vs_0p25`
2. `a3_da0p5_dist_acc_vs_0p25`
3. `a3_minus_a5_dyngate_gain`
4. `a3_da0p5_minus_a4_da1p5`

Secondary: `a3_da0p5_minus_a2_da0p0`, `aug2x_acc_diff`.

### B. Unified Single-Network Cross-Task Parity v5 (`results/fixation_boat/fixation_unified_parity_v5.json`)
ONE frozen `Hierarchy7Config`: `dt_ms=5.0, v1_ms_scale=1.35, v1_ss_scale=1.60, use_std=True, use_nmda=True, use_stf=True, use_context_pe=True, use_transition_predictor=True, use_wm_hierarchy_gate=False, use_dual_pathway_pe=True, use_dms_calibrated_gate=False, use_omit_persev_cancel=False, use_dms_dynamic_gate=True, use_stf_aware_omit_v4=True, use_subcritical_wm_v5=True, use_subcritical_gate_v6=True`.

## 4. Formal Verification
Lean 4.28.0 (`formal/fixation_glo_lean/FixationGloLean/FixationV6Theorems.lean`):
- `subcritical_gate_beats_distractor_threshold` (`DMS-5`)
- `lower_deadzone_strictly_strengthens_subcritical_gate` (`DMS-6`)
Total: `50/50` theorems, zero `sorry`, `[propext, Classical.choice, Quot.sound]` only.

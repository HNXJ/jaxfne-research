# Pre-Execution Specification: Fixation Automata Round 5 (`DMS-3..4`, `OGLO-10`)

Status: **FROZEN BEFORE EXECUTION** (dev seeds only; zero locked/retired seeds; zero oracle flags; strict omission firewall).

Baseline: `HNXJ/jaxfne-research@dev@284b28e4` (`jaxfne==0.5.19`).

## 1. Hypotheses & Mechanistic Change (`use_subcritical_wm_v5: bool = False`)
1. **Baseline-referenced `ff_f`** (`kk >= 1`): `0.90 * max(0.0, r_f[kk - 1] - 4.0)` replaces raw `0.55 * r_f[kk - 1]`, eliminating geometric baseline compounding across the 7-area hierarchy so the silent fixed point is exactly `4.0 Hz`.
2. **Hierarchical subcritical `rec_wm_v5`** (`hk`-localized): `use_nmda * (0.95 * hk * g_nm_k * s_nmda[kk]) * (0.35 + 0.65 * use_stf * u_stf[kk])`. Early visual areas (`V1..V4`) remain transient; associative/PFC areas stay strictly subcritical even at `DA = 0.5`, preventing cross-trial attractor lock-in while preserving the D1/D2 inverted-U distractor gate.
3. **Upstream-aware omission cancellation (`OGLO-10`)** at `kk == n_k - 1`: `omit_id_v5 = use_trans * gate_omit * (10.0 * pred_p_hold_n - (1.0 - pred_p_hold_n) * (ff_f_gated + 7.5 * rec_wm + 3.0 * clip(s_nmda[kk], 0.0, 1.5)))`, canceling both residual upstream `FEF` drive `ff_f_gated` and local `7.5 * rec_wm`.
4. **Directional statistical safeguard:** Report both `all_m4_holm_lt_0p05` (two-sided) and `all_m4_positive_and_holm_lt_0p05` (`holm_p < 0.05` AND `mean > 0.0` for all 4 contrasts).

## 2. Seeds & Firewalls
- `DMS_DEV_SEEDS_8 = [6018..6025]` (`[6027..6034]` locked)
- `OGLO_7AREA_DEV_8 = [4050..4057]` (`OGLO5_CONF_SEEDS_8 = [4027..4034]` locked)
- `GLO_7AREA_DEV_8 = [2060..2067]`
- `FOURGLO_DEV_SEEDS_8 = [5018..5025]` (`[5027..5034]` locked)
- `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets.

## 3. Pre-Registered Arm Tables & `m = 4` Exact Sign-Flip Holm Contrasts

### A. Fixation-DMS v5 (`results/fixation_dms/fixation_dms_v5.json`)
Arms (7): `DMS5_A0_NoNMDA_Clean`, `DMS5_A1_DynGate_Clean`, `DMS5_A2_DynGate_Dist_DA0p0`, `DMS5_A3_DynGate_Dist_DA0p5`, `DMS5_A4_DynGate_Dist_DA1p5`, `DMS5_A5_Legacy_Dist_DA0p5` (`use_dms_dynamic_gate=False, use_subcritical_wm_v5=False`), `DMS5_A6_Aug2x_Dist_DA0p5` (`scale_n = 2.0`).

`m = 4` Holm contrasts:
1. `a1_clean_acc_vs_0p25`
2. `a3_da0p5_dist_acc_vs_0p25`
3. `a3_minus_a5_dyngate_gain`
4. `a3_da0p5_minus_a4_da1p5`

Secondary: `a3_da0p5_minus_a2_da0p0`, `aug2x_acc_diff`.

### B. Fixation-OGLO 7-Area Stage 6f (`results/fixation_oglo/fixation_oglo_7area_stage6f_v1.json`)
Base config: `n_feat=2, use_std=True, use_nmda=True, use_stf=True, use_context_pe=True, use_transition_predictor=True, use_dual_pathway_pe=True, use_dms_dynamic_gate=True, use_stf_aware_omit_v4=True, use_subcritical_wm_v5=True`.

Arms (5): `A7_S6F_A2_SOA1000`, `A7_S6F_A3_SOA1200`, `A7_S6F_A4_SOA1500`, `A7_S6F_A5_Aug2x_SOA1200`, `A7_S6F_A6_DT2p5_SOA1200`.

`m = 4` Holm contrasts:
1. `a3_selectivity_vs_0`
2. `a3_pfc_o_temp_delay_vs_0`
3. `a3_pfc_o_ident_vs_0`
4. `a4_soa1500_o_ident_vs_0`

### C. Unified Single-Network Cross-Task Parity v4 (`results/fixation_boat/fixation_unified_parity_v4.json`)
ONE frozen `Hierarchy7Config`: `dt_ms=5.0, v1_ms_scale=1.35, v1_ss_scale=1.60, use_std=True, use_nmda=True, use_stf=True, use_context_pe=True, use_transition_predictor=True, use_wm_hierarchy_gate=False, use_dual_pathway_pe=True, use_dms_calibrated_gate=False, use_omit_persev_cancel=False, use_dms_dynamic_gate=True, use_stf_aware_omit_v4=True, use_subcritical_wm_v5=True`.

## 4. Formal Verification
Lean 4.28.0 (`formal/fixation_glo_lean/FixationGloLean/FixationV5Theorems.lean`):
- `subcritical_wm_prevents_attractor_lockin` (`DMS-3`)
- `d1_d2_inverted_u_distractor_gate` (`DMS-4`)
- `upstream_and_wm_omission_cancel_preserves_identity` (`OGLO-10`)
Total: `48/48` theorems, zero `sorry`, `[propext, Classical.choice, Quot.sound]` only.

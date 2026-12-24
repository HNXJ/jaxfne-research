# Synthesis: `jaxfne-integrated-*` City v2 (`TC–RE`, Ketamine NMDA, Multi-Condition FIM)

**Date:** 2026-12-24 · **Engine:** pinned `jaxfne==0.5.19` (`results/jaxfne_0519_migration.json`, `verdict=PASS`)  
**Pre-Execution Spec:** [`SPEC_JAXFNE_INTEGRATED_CITY_V2_PHARM_TCRE_FIM.md`](SPEC_JAXFNE_INTEGRATED_CITY_V2_PHARM_TCRE_FIM.md)  
**Receipt:** [`results/integrated_city/jaxfne_integrated_city_v2_pharm_tcre_fim.json`](../../results/integrated_city/jaxfne_integrated_city_v2_pharm_tcre_fim.json) (`34.10 s`)  
**Disjoint Dev Seeds:** `INTEGRATED_CITY_V2_DEV_8 = [9018..9025]` (`[9027..9034]` locked)  
**Firewall:** `empirical_omission_data_accessed = false` · City v1 `core.py` defaults untouched.

## 1. Key Results
- **Physics invariants (`all_physics_pass = true`):** Sarvas radial MEG null `0.00e+00`, closed PK mass balance `1.78e-16`, open PK pass, Kirchhoff `< 1e-12` across all 8 seeds.
- **Propofol (`GABA_A` + `TC–RE` rebound loop):** `propofol_high_dE = -3.504 Hz` (`propofol_high_suppresses_e = true`); `ThalamocorticalState` satisfies exact zero-coupling identity (`g_tc_ctx = 0.0 -> 0.0`) and Propofol prolongs `RE -> TC` `s_gabaa_re`.
- **Multi-condition pharmacological FIM rank breakthrough (`jax.jacfwd`):**
  - `SingleCondition_Baseline_MEG_EEG`: **`2 / 4`** (rank-deficient)
  - `MultiCondition_Pharm_MEG_EEG` (`Baseline + Propofol + Ketamine_Subanes + ACh`): **`3 / 4`** (+1 rank lifted purely by non-invasive pharmacological perturbations)
  - `MultiCondition_Pharm_4Modality` (`MEG + EEG + LFP + SPK`): **`4 / 4`** (full rank)
- **Preserved negative — Ketamine (`NMDA`):** `ketamine_sub_dE = -0.664 Hz` vs `ketamine_anes_dE = -0.426 Hz` (`ketamine_subanes_disinhibits_vs_anes = false`). Subanesthetic PV-preferential NMDA reduction still reduced `E` rate more than the anesthetic condition in this circuit parameterization; requires a dedicated mechanistic ablation separating `E->E` vs `E->PV` NMDA reversal/conductance before Contest 3.

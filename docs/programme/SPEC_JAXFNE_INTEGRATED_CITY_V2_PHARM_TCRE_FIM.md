# `jaxfne-integrated-*` City v2 Spec — Districts 3 & 4 (`TC–RE`, Ketamine NMDA, Multi-Condition FIM)

**Status:** `SEALED_PRE_EXECUTION` · **Date:** 2026-12-24  
**Engine:** pinned `jaxfne==0.5.19`  
**Disjoint Seeds:** `INTEGRATED_CITY_V2_DEV_8 = [9018..9025]` (`[9027..9034]` reserved/locked)  
**Firewall:** `empirical_omission_data_accessed = false` · Zero retired seeds permitted.

## Hypotheses Tested (Without Retuning City v1 `core.py`)
1. **Ketamine PV-preferential NMDA disinhibition:** With realistic recurrent NMDA drive onto PV (`k_nmda_epv = 2.40`), subanesthetic Ketamine (`0.25 µg/mL`) produces higher excitatory rate than anesthetic Ketamine (`2.5 µg/mL`) (`ΔE_sub > ΔE_anes`).
2. **Thalamocortical `TC–RE` rebound coupling:** Bidirectional `TC–RE` loop (`h_T`, `h_H`, Propofol-sensitive `RE -> TC` `GABA_A`) satisfies exact zero-coupling identity (`g_tc_ctx == 0 -> 0`).
3. **Breaking District 5's rank-1/4 FIM degeneracy:** Exact `jax.jacfwd` FIM compares `SingleCondition_Baseline_MEG_EEG` vs `MultiCondition_Pharm_MEG_EEG` (`Baseline + Propofol + Ketamine_Subanes + ACh`) vs `MultiCondition_Pharm_4Modality`.

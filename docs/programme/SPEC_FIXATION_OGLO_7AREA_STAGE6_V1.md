# Fixation-OGLO — 7-Area Stage 6 Spec (Calibrated Schmitt-IOI + Gain Budget)

**Status:** `SEALED_PRE_EXECUTION` · **Date:** 2026-12-23  
**Disjoint Seeds:** `OGLO_7AREA_DEV_8 = [4050..4057]` ONLY (`OGLO5_CONF_SEEDS_8 = [4027..4034]` and `/mnt/f/nwb-omission` strictly LOCKED).  
**Firewall:** `empirical_omission_data_accessed = false`, `use_is_stim_flag = false`.

## Arms (`V1 -> V2 -> V4 -> TEO -> LIP -> FEF -> PFC`)
1. `A7_S6_A1_Fixed1Hz_SOA1200` (fixed `1.00 Hz` clock control, `SOA = 1200 ms`)
2. `A7_S6_A2_CalSchmitt_SOA1000` (adaptive calibrated Schmitt-IOI, `SOA = 1000 ms`)
3. `A7_S6_A3_CalSchmitt_SOA1200` (adaptive calibrated Schmitt-IOI, `SOA = 1200 ms`)
4. `A7_S6_A4_CalSchmitt_SOA1500` (adaptive calibrated Schmitt-IOI, `SOA = 1500 ms`)
5. `A7_S6_A5_Aug2x_SOA1200` (`ScaleN = 2.0` invariance check at `SOA = 1200 ms`)

## Primary Contrasts (`m = 4`, Holm floor `4/128 = 0.03125`)
`a3_minus_a1_selectivity`, `a3_minus_a1_pfc_o_temp_delay`, `a3_minus_a1_fef_o_temp_delay`, `a5_aug2x_minus_a3_selectivity`. Admissibility ceiling: `p4 PFC E < 18.0 Hz`.

# Fixation-FourGLO — v1 Specification (4-Stimulus SSA vs Oddball Dissociation)

**Status:** `SEALED_PRE_EXECUTION` · **Date:** 2026-12-23  
**Disjoint Seeds:** `FOURGLO_DEV_SEEDS_8 = [5018..5025]` (`[5027..5034]` reserved/locked).  
**Firewall:** `zero_omissions_verified = true`, `empirical_omission_data_accessed = false`.

## Paradigm (`{A, B, C, D}`)
- `main`: `AAAB` (60% expected change), `AAAA` (20% global repeat oddball), `AAAC` (20% novel-identity global oddball).
- `many_standards`: equiprobable non-repeating `ABCD` permutations (SSA control).

## Arms & Primary Contrasts (`m = 4`, Holm)
Arms: `FG_A0_DynamicSTD_Context`, `FG_A1_NoSTD_Context`, `FG_A2_DynamicSTD_NoContext`.
1. `pure_ssa_V1_AAAA_minus_ABCD`
2. `expected_change_LO_V1_AAAB_minus_ABCD`
3. `global_repeat_GO_PFC_AAAA_minus_AAAB`
4. `novel_identity_GO_PFC_AAAC_minus_AAAB`

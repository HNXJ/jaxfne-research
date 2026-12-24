# Fixation-DMS — v1 Specification (Working Memory & DA D1 Distractor Resistance)

**Status:** `SEALED_PRE_EXECUTION` · **Date:** 2026-12-23  
**Disjoint Seeds:** `DMS_DEV_SEEDS_8 = [6018..6025]` (`[6027..6034]` reserved/locked).  
**Firewall:** `zero_omissions_verified = true`, `empirical_omission_data_accessed = false`.

## Paradigm & Bridge to `jaxfne-integrated-*`
Continuous-time Delayed Match-to-Sample: `FX (500 ms) -> Sample S in {A,B,C,D} (500 ms) -> Delay (1500 ms; clean or mid-delay distractor X != S) -> Test T (500 ms; 50/50 match/non-match)`. Directly imports `jomission.integrated.pharmacology.da_modulation`.

## Arms & Primary Contrasts (`m = 4`, Holm)
1. `DMS_A0_NoNMDA_NoSTF_Clean` (negative control)
2. `DMS_A1_NMDA_STF_Clean` (NMDA + STF working memory, clean delay)
3. `DMS_A2_NMDA_STF_Distractor` (mid-delay distractor)
4. `DMS_A3_DA_D1_Mod_Distractor` (`da_modulation(0.5)` optimal D1 NMDA/GABA_A boost under distractor)

Endpoints: causal late-delay match/non-match `ROC-AUC` vs exact null `0.50` (+ shuffled-label control), delay sample decoding vs chance `0.25`, `a1 - a0`, and `a3 - a2` distractor rescue.

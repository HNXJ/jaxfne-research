# Fixation-GLO — 7-Area Gain-Budgeted WX v2 Spec

**Status:** `SEALED_PRE_EXECUTION` · **Date:** 2026-12-23  
**Frozen Reference:** `paper/jomission_fixation_glo_v2_wx/` (`2f8b1ac9`, untouched)  
**Disjoint Seeds:** `GLO_7AREA_DEV_8 = [2060..2067]` ONLY (all retired `2018..2042`, `2050..2057`, `3018..3034`, `4018..4034`, `1377` refused).  
**Firewall:** `zero_omissions_verified = true`, `empirical_omission_data_accessed = false`.

## Question & Arms
Tests whether analytical mean-field gain budgeting (`compute_gain_budget_factors` across `V1 -> V2 -> V4 -> TEO -> LIP -> FEF -> PFC`) allows local `V1 M->S` (`1.35×`) + `S->S` (`1.60×`) amplification while keeping `PFC E <= 17.5 Hz`, and checks `ScaleN = 2.0` augmentation invariance.

| Arm | `v1_ms_scale` | `v1_ss_scale` | `scale_n` |
| --- | ---: | ---: | ---: |
| `GLO7_C0_Baseline` | `1.00` | `1.00` | `1.0` |
| `GLO7_C1_GainBudget_MS_SS` | `1.35` | `1.60` | `1.0` |
| `GLO7_C2_GainBudget_Aug2x` | `1.35` | `1.60` | `2.0` |

## Primary Contrasts (`m = 2`, exact paired sign-flip + LOSO control variate)
1. `c1_minus_c0_V1_S_minus_M`
2. `c2_minus_c0_V1_S_minus_M`

# Pre-Execution Specification: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v3` — Pareto Lead-Damping Operating Point)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R6 v2` `PARTIAL_NEGATIVE` (`origin/dev@aa012727`, `4/6` PASS [`G1/G3/G5/G6`], `0/330` aborts, `max_r50 = 0.8315`; `G2/G4` failed at `kd_sens_pA = 95.0`; `v1` and `v2` preserved immutably)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`LARGE_R6_V3_DEV_SEEDS_20 = [16391..16410]`** (`dt = 0.05 ms` on `[16391..16396]`; strictly disjoint from `Large R1–R2` `[16101..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `Large R3 v1` `[16141..16150]`, `Large R4 v1` `[16151..16160]`, `Large R3 v2–v3` `[16161..16200]`, `Large R5` `[16201..16220]`, `Large R6 v1` `[16241..16260]`, reserved `R7–R8` `[16261..16300]`, `Large R3 v4–v6` `[16301..16360]`, `Large R4 v2` `[16361..16370]`, and `Large R6 v2` `[16371..16390]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r6_fourglo_v3.json` (`v1`, `v2` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r6_v3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1`, `v2` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta vs `Large R6 v2`: `r1.kd_sens_pA: 95.0 → 70.0`

- **Frozen `EGMParams()` (all `30` fields untouched):** `x_static_nostd = 0.65`, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, and all `26` other `EGMParams` fields identical to `Lite R6 v4`, `Mid R6`, `Large R6 v1`, and `Large R6 v2`.
- **Single parameter delta vs `v2`:** `r1.kd_sens_pA: 95.0 → 70.0` (`motor_gain = 0.40`, `tau_readout_s = 0.04` unchanged), targeting the Pareto balance between delayed-loop fixation phase margin (`v1` `kd = 55.0`: `3/60` `NoSTD` aborts [`3/300` total `dt = 0.1 ms` trials]) and `V1(M)` motor-derivative interference (`v2` `kd = 95.0`: `0/330` aborts, `aaab_max_p3_eneg = 0.2246`, `T_sel = +0.2088`, `Rep GO = +0.538 Hz`).

## 2. Matched-Seed Diagnostic Evidence on Spent `v1` Seeds `[16241..16260]`

1. **Phase 1 screen (`[16246, 16260, 16241, 16250]` × `7` core conds = `28` trials each):**

| Candidate | `mg` | `kd` | `tau_readout_s` | Aborts | `max_r50` | `LO` (Hz) | `sSTD abl` (Hz) | `T_sel` | `p3_eneg` | `Rep GO` (Hz) | `Nov GO` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tau002` | `0.40` | `55.0` | `0.02` | `0/28` | `0.8115` | `-0.347` | `-3.819` | `+0.461` | `0.250` | `+1.563` | `+4.905` |
| **`kd070` (selected)** | **`0.40`** | **`70.0`** | **`0.04`** | **`0/28`** | **`0.7389`** | **`+3.646`** | **`+3.125`** | `+0.429` | **`0.000`** | **`+2.083`** | **`+5.252`** |

2. **Phase 2 full 20-seed × 7-core-condition (`140`-trial) matched-seed verification (`kd070`, spent `[16241..16260]`):**
   - `140/140` completed, **`0/140` aborts** across all `7` core conditions (`AAAB_std`, `AAAA_rep_go`, `AAAC_nov_go`, `NoSTD_AAAB_std`, `NoSTD_AAAA_rep_go`, `NoSTD_DCBA_ms`, `Alpha0_AAAB_std`), `max_r50 = 0.8144`, `max_rate_hz = 14.74 Hz`.
   - `expch_lo_v1_ch = +4.340 Hz` (`16/20`, `p_sf = 0.000259`); `expch_lo_v1_ch_nostd = +1.806 Hz` (`11/20`, `p_sf = 0.0431`); `expch_lo_sstd_ablation = +2.535 Hz` (`12/20`, `p_sf = 0.0353`).
   - `t_selectivity_aaab = +0.4331` (`20/20`, `p_sf = 1.91e-6`); `aaab_pre_p4_yhat = 0.4757`; `aaab_max_p3_eneg = 0.1664`.
   - `rep_go_pfc = +2.431 Hz` (`12/20`, `p_sf = 0.000732`); `nov_go_pfc = +5.356 Hz` (`17/20`, `p_sf = 1.53e-5`).

## 3. Qualification Gates (`LR6-G1..LR6-G6`, 100% Unchanged)

Identical to [`SPEC_LARGE_R6_EGM.md`](SPEC_LARGE_R6_EGM.md) §2 (`300` `dt = 0.1 ms` main trials + `30` `dt = 0.05 ms` trials on `[16391..16396]` = `330` total trials). Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.

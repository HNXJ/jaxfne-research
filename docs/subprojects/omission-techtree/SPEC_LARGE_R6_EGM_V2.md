# Pre-Execution Specification: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v2` — Lead-Damping Phase Margin)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R6 v1` `PARTIAL_NEGATIVE` (`origin/dev@cb31d105`, `4/6` PASS [`G3–G6`]; `G1/G2` failed on `3/60` `NoSTD` delayed-loop overshoot aborts; preserved immutably at `works/fixation-oglo/data/techtree_large_r6_fourglo_v1.json`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`LARGE_R6_V2_DEV_SEEDS_20 = [16371..16390]`** (`dt = 0.05 ms` on `[16371..16376]`; strictly disjoint from `Large R1–R2` `[16101..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `Large R3 v1` `[16141..16150]`, `Large R4 v1` `[16151..16160]`, `Large R3 v2–v3` `[16161..16200]`, `Large R5` `[16201..16220]`, `Large R6 v1` `[16241..16260]`, reserved `R7–R8` `[16261..16300]`, `Large R3 v4–v6` `[16301..16360]`, and `Large R4 v2` `[16361..16370]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r6_fourglo_v2.json` (`v1` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r6_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta vs `Large R6 v1`: `r1.kd_sens_pA: 55.0 → 95.0`

- **Frozen `EGMParams()` (100% untouched):** `x_static_nostd = 0.65`, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, and all `26` other `EGMParams` fields identical to `Lite R6 v4`, `Mid R6`, and `Large R6 v1`.
- **Single parameter delta vs `v1`:** `r1.kd_sens_pA: 55.0 → 95.0` (`motor_gain = 0.40` unchanged). Stronger sensory derivative lead restores phase margin across the 7-area `68 ms` `V1→PFC` loop without starving `Alpha0` motor authority or modifying `EGMParams()`.

## 2. Diagnostic Evidence on Spent `v1` Seeds `[16241..16260]`

1. **Abort-waveform trace (`mg = 0.40, kd = 55.0, x_static_nostd = 0.65`):**
   - `16246 NoSTD_AAAB_std`: aborted during `ACTIVE` step `333` (`t = 6.66 s`, `max_traj_r = 0.9947`, `len_traj_r = 1032`, final `r = 0.2561`).
   - `16260 NoSTD_DCBA_ms`: aborted during `ACTIVE` step `319` (`t = 6.38 s`, `max_traj_r = 0.9998`, `len_traj_r = 1013`, final `r = 0.1949`).
   - Both exhibit classic underdamped delayed-loop overshoot followed by clean re-acquisition.
2. **Falsified `x_static_nostd` hypothesis (`3` `NoSTD` conds × `20` spent seeds = `60` trials each):**
   - `x_static_nostd = 0.65` (`v1`): `3/60` aborts (`16246` × 2, `16260` × 1).
   - `x_static_nostd = 0.80` (`w_static = 0.90`): `2/60` aborts (`NoSTD_AAAB_std: 1`, `NoSTD_AAAA_rep_go: 1`, `max_r50 = 0.9906`).
   - `x_static_nostd = 0.85` (`w_static = 0.925`): `5/60` aborts (`NoSTD_AAAB_std: 2`, `NoSTD_AAAA_rep_go: 2`, `NoSTD_DCBA_ms: 1`, `max_r50 = 0.9996`).
3. **Phase 2 lead-damping screen (`[16246, 16260, 16241, 16250]` × `4` hard conds = `16` trials each):**

| Candidate | `motor_gain` | `kd_sens_pA` | Aborts | `max_r50` | `max_rate` (Hz) | `NoSTD LO` (`n=4`, Hz) |
|---|---:|---:|---:|---:|---:|---:|
| `mg040_kd75` | `0.40` | `75.0` | `0/16` | `0.6990` | `14.39` | `0.000` |
| **`mg040_kd95` (selected)** | **`0.40`** | **`95.0`** | **`0/16`** | **`0.6762`** | `14.21` | `+1.042` |
| `mg045_kd75` | `0.45` | `75.0` | `0/16` | `0.9044` | `13.98` | `-3.125` |
| `mg035_kd75` | `0.35` | `75.0` | `0/16` | `0.7107` | `14.27` | `0.000` |

4. **Phase 3 full 20-seed stress verification (`mg040_kd95`, `20` spent seeds × `4` hard conds = `80` trials):** `80/80` completed, **`0/80` aborts** (`NoSTD_AAAB_std: 0`, `NoSTD_AAAA_rep_go: 0`, `NoSTD_DCBA_ms: 0`, `Alpha0_AAAB_std: 0`), `max_r50 = 0.8255`, `max_rate_hz = 14.50 Hz`, `expch_lo_v1_ch_nostd = +1.042 Hz` (`SD 2.009`, `8/20` pos, `p_sf = 0.0391`; implied `sSTD` ablation vs `v1` `Full` `+3.438` = **`+2.396 Hz`**), `pure_ssa_v1_ch_nostd = +1.354 Hz` (`SD 2.854`, `8/20` pos, `p_sf = 0.0352`).

## 3. Qualification Gates (`LR6-G1..LR6-G6`, 100% Unchanged)

Identical to [`SPEC_LARGE_R6_EGM.md`](SPEC_LARGE_R6_EGM.md) §2 (`300` `dt = 0.1 ms` main trials + `30` `dt = 0.05 ms` trials on `[16371..16376]` = `330` total trials). Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.

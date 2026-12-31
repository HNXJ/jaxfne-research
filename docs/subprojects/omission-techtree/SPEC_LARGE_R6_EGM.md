# Pre-Execution Specification: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v1`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R5 v1` `QUALIFIED` (`origin/dev@5c2de641`, `6/6` PASS / `10/10` keys, `0/270` aborts)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` intra-column ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`LARGE_R6_DEV_SEEDS_20 = [16241..16260]`** (`dt = 0.05 ms` on `[16241..16246]`; strictly disjoint from `Large R1–R2` `[16101..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `Large R3 v1` `[16141..16150]`, `Large R4 v1` `[16151..16160]`, `Large R3 v2–v3` `[16161..16200]`, `Large R5` `[16201..16220]`, reserved `R7–R8` `[16261..16300]`, `Large R3 v4–v6` `[16301..16360]`, and `Large R4 v2` `[16361..16370]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r6_fourglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r6_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen `EGMParams` and Single 7-Area Stability-Basin Adjustment (`mg = 0.40`)

- **Frozen `EGMParams()` (100% identical to `Lite R6 v4` and `Mid R6`):** `V1(M)` afferent, `tau_r_ctx_s = 0.08`, `evt_thr = 0.32`, `ref_steps = 10`, `onset_lag_steps = 12`, `tau_seq_s = 0.50`, `tau_hold_s = 4.0`, `tau_gap_s = 0.08`, `k_sw = 2.0`, `th_rep = 2.20`, `eta_T = 2.5`, `tau_T_s = 25.0`, `x_static_nostd = 0.65`, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`.
- **Single base-controller delta (`r1.motor_gain = 0.40`):** Unlike `R3 v6` (long-block `250 pA` flashes), `FourGLO` drives unidirectional `AAA` channel-0 pulses and includes lower-rate `alpha = 0.0` controls (`<= 5.30 Hz` max cell rate across the 4-gain sweep). On unused diagnostic seeds `[16135..16138]`, a 4-gain stability-basin sweep (`6` discriminating conditions, `96` trials total) revealed a U-shaped delayed-loop basin:

| `motor_gain` (`[16135..16138]`, 6 conds) | Aborts (`α=0`) | `max_r50` (`α=0.02` / all) | `ExpCh LO` (Hz) | `NoSTD LO` (Hz) | `sSTD abl` (Hz) | `Rep GO` (Hz) | `Nov GO` (Hz) | `T_sel` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.30` | `1` (`1`) | `0.7461` / `0.9998` | `+1.736` | `+2.951` | `-1.215` | `+5.859` | `+11.675` | `+0.737` |
| `0.35` | `2` (`0`) | `0.9965` / `0.9965` | `+3.125` | `+3.993` | `-0.868` | `+2.344` | `+5.295` | `+0.524` |
| **`0.40` (selected)** | **`0` (`0`)** | **`0.7058` / `0.7596`** | `+1.736` | `-0.174` | **`+1.910`** | `+1.866` | `+4.601` | `+0.459` |
| `0.45` | `0` (`0`) | `0.8774` / `0.9726` | `+2.951` | `+0.521` | `+2.431` | `+2.908` | `+7.118` | `+0.474` |

- **Full 15-condition `mg = 0.40` diagnostic pilot (`[16135..16138]`, `60` trials, `188.7 s`):** `60/60` completed, `0` aborts (`0` across all 15 conditions), `all_finite = true`, `max_r50 = 0.8952`, `max_rate_hz = 14.50 Hz`, `NoStim yh_max = 0.0 / e_sum = 0.0`, `expch_lo_v1_ch = +1.736 Hz`, `expch_lo_sstd_ablation = +1.910 Hz`, `pure_ssa_v1_ch = +4.861 Hz`, `expch_lo_v1_matched = -0.564 Hz` *(diagnostic note matching `Mid R6`'s `-0.790 Hz`)*, `t_selectivity_aaab = +0.4587`, `t_ab_vs_nostim = +0.4783`, `rep_go_pfc = +1.866 Hz` (`ctx_abl = +1.997 Hz`), `nov_go_pfc = +4.601 Hz` (`ctx_abl = +3.950 Hz`, `vs_dbac = +5.035 Hz`), `rep_go_pfc_s = +3.125 Hz`, `nov_go_pfc_s = +6.771 Hz`, `aaab_pre_p4_yhat = 0.4083`, `aaab_max_p3_eneg = 0.4888`, `ephaptic_aaab = +1.172 Hz`, `ephaptic_aaac = -0.043 Hz`.
- **Qualification cohort:** `15` conditions × `20` seeds (`300` `dt = 0.1 ms` trials) + `5` `DT005_COND_NAMES` × `6` seeds (`30` `dt = 0.05 ms` trials on `[16241..16246]`) = **`330` trials**, executed via balanced per-`(seed, cond_chunk)` spawn dispatch (`dt005` single-condition tasks first, then 3-condition main chunks) with persistent XLA caching in main and worker processes.

## 2. Qualification Gates (`LR6-G1..LR6-G6`, Exact Frozen `Lite R6 v4 / Mid R6` Thresholds)

- **`LR6-G1_closure_determinism_firewall`:** `300/300` `dt = 0.1 ms` completed, `total_aborts_01 == 0`, `all_finite_01`, `max_r50_01 < 1.0`, `max_rate_01_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0`, `eph_cross_area_edges == 0`.
- **`LR6-G2_adaptation_lo_sstd`:** `expch_lo_v1_ch` mean `> 0.0` & `p_sf_two_sided < 0.05`; `expch_lo_sstd_ablation` mean `> 0.0` & `p_sf_two_sided < 0.05`.
- **`LR6-G3_context_selectivity_nostim`:** `t_selectivity_aaab` mean `> 0.0` & `p_sf_two_sided < 0.05`; `t_ab_vs_nostim` mean `> 0.0` & `p_sf_two_sided < 0.05`; `nostim_yh_max_ev < 0.05`; `nostim_e_sum_ev < 0.05`.
- **`LR6-G4_go_dissociation_noctx`:** `rep_go_pfc`, `rep_go_ctx_ablation`, `nov_go_pfc`, and `nov_go_ctx_ablation` all mean `> 0.0` & `p_sf_two_sided < 0.05`.
- **`LR6-G5_dt005_robustness`:** `30/30` `dt = 0.05 ms` completed, `total_aborts_005 == 0`, `all_finite_005`, `max_rate_005_hz < 40.0`, `dt005_t_selectivity > 0.0`, `dt005_nostim_yh_max_ev < 0.05`.
- **`LR6-G6_ephaptic_audit_and_viz`:** Ephaptic audit contrasts (`ephaptic_aaab`, `ephaptic_aaac`) reported verbatim; all 4 `V0–V3` PNGs saved under `docs/subprojects/omission-techtree/figures/` with relative paths and dynamic `V2` abort count / context `ylim`.

Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.

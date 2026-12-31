# Pre-Execution Specification: Tier 3 `Large` — Rung 7 (`fixation dms`, EGM-WM Dwell-Schmitt `v1`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R6 v5` `QUALIFIED` (`origin/dev@c7f0e3fc`, `6/6` PASS, `0/630` aborts, `max_r50 = 0.8929`) and `Mid R7 v2` `QUALIFIED` (`6/6` PASS, `0/690` aborts, `y_ortho_acc = 0.975`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Reserved disjoint development seeds **`LARGE_R7_DEV_SEEDS_20 = [16261..16280]`** (`dt = 0.05 ms` on `[16261..16266]`; strictly disjoint from `Large R1–R6` `[16101..16260]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, reserved `R8` `[16281..16300]`, and overflow `[16301..16470]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r7_dms_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r7_v1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Zero-Tuning Carryover Architecture

- **Spiking-network controller (`LARGE_R7_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS`):** `motor_gain = 0.32`, `kd_sens_pA = 70.0`, `kp_sens_pA = 180.0`, `d_obs_clip = 8.0`, `tau_readout_s = 0.04` (carried forward unchanged from `QUALIFIED` `Large R6 v5`).
- **DMS working-memory/comparator (`LARGE_R7_PARAMS == MID_R7_V2_PARAMS`):** `g_wm_pA = 25.0`, `g_choice_pA = 160.0`, `tau_wm_s = 6.0`, `m_lock = 0.70`, `onset_mode = "schmitt"`, `dwell_steps = 2`, `ref_steps = 10`, `onset_lag_steps = 12`, `g_om_pA = 0.0` (carried forward unchanged from `QUALIFIED` `Mid R7 v2`).

## 2. Diagnostic Pilot Evidence (`3` Candidates × `[16135..16138]` × `8` Key DMS Conditions = `96` Trials)

| Candidate (`g_wm_pA = 25.0`) | `mg` / `kd` | Aborts | `max_r50` | `max_rate` (Hz) | `wm_d100` | `wm_dist` | `comp_m` | `comp_nm` | `pfc_s_choice` | `dpx_cd-cc` | `y_acc` / `y_dist` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r6v5_mg032_kd70_gwm25` (selected)** | **`0.32 / 70.0`** | **`0/32`** | `0.6235` | **`20.19`** | `0.8757` | `0.8201` | `0.6555` | **`0.6990`** | `+2.500` | **`+0.0645`** | **`1.00 / 1.00`** |
| `r5_mg030_kd55_gwm25` | `0.30 / 55.0` | `0/32` | `0.5470` | `21.70` | `0.8754` | `0.8194` | `0.6556` | `0.6972` | `+0.417` | `+0.0349` | `1.00 / 1.00` |
| `default_mg045_kd55_gwm25` | `0.45 / 55.0` | `0/32` | `0.8599` | `20.75` | `0.8764` | `0.8201` | `0.6775` | `0.6859` | `+2.708` | `+0.0534` | `1.00 / 1.00` |

All three candidates yielded `0.0` on `nostim_max_m_wm`, `nostim_max_d`, `d100_max_sample_d`, and `dist_max_m_wm_other`. `r6v5_mg032_kd70_gwm25` was selected for zero-shot parameter continuity with `Large R6 v5`, lowest `max_rate`, wide `max_r50` margin, strongest `delta_px_cd_minus_cc`, and clear `pfc_s_choice` separation.

## 3. Qualification Gates (`LR7-G1..LR7-G6`, Exact Unchanged `Lite R7 v3` / `Mid R7 v2` Thresholds)

Total schedule: `660` `dt = 0.1 ms` main trials (`20 × 33` `DMS_QUAL_CONDITIONS`) + `30` `dt = 0.05 ms` trials (`6 × 5` `DMS_QUAL_DT005_COND_NAMES` on `[16261..16266]`) = `690` total trials.

- **`LR7-G1_closure_determinism_firewall`:** `660/660` done, `0` aborts, `all_finite`, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0`, `eph_cross_area_edges == 0`.
- **`LR7-G2_nostim_silence_no_premature_comp`:** `nostim_max_m_wm < 0.05`, `nostim_max_d < 0.05`, `d100_max_sample_d < 0.05`.
- **`LR7-G3_delay_retention_distractor_immunity`:** `delay_m_wm_sel_d100 > 0.70` (`p_sf < 0.05`), `delay_m_wm_sel_dist > 0.70` (`p_sf < 0.05`), `dist_max_m_wm_other < 0.05`.
- **`LR7-G4_neural_match_nonmatch_comparison`:** `comp_match_d100 > 0.40` (`p_sf < 0.05`), `comp_nonmatch_d100 > 0.40` (`p_sf < 0.05`), `pfc_s_choice_nm_minus_m_d100 > 0.0` (`p_sf < 0.05`).
- **`LR7-G5_unconfounded_behavior_and_ablations`:** `delta_px_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `y_ortho_acc > 0.75`, `nowm_max_d == 0.0`, `ablation_y_nowm > 0.0` (`p_sf < 0.05`), `|y_nowm| < |y_d100| / 2`, `delay_m_wm_sel_y_nocomp > 0.70`, `nocomp_max_d == 0.0`, `ablation_y_nocomp > 0.0` (`p_sf < 0.05`), `|y_nocomp| < |y_d100| / 2`.
- **`LR7-G6_dt005_robustness`:** `30/30` done, `0` aborts, `all_finite`, `max_cell_rate_hz < 40.0`, `dt005_nostim_max_m_wm < 0.05`, `dt005_d100_delay_m_wm_sel > 0.70`.

## 4. Visualization Self-Improvements & Mechanistic Scope Boundary

- **Visualizations:** `V1` places its legend above the axes (`bbox_to_anchor=(1.0, 1.01)`, `pad=28`) to eliminate `PFC` spike overlap; `V3` adds `95% CI` whiskers on Panels 2 and 3 (matching receipt `ci95_high - mean`, falling back to `1.96·SE`); all `V0–V3` titles explicitly carry `Large R7 v1`.
- **Mechanistic boundary:** Evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 315`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle `m_wm` buffer and multiplicative match/nonmatch comparator). Does **not** establish spiking-only endogenous persistent delay firing, biophysical uniqueness, or biological validation.

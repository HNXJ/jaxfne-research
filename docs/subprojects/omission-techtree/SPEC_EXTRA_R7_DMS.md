# Pre-Execution Specification: Tier 4 `Extra` — Rung 7 (`fixation dms`, EGM-WM Dwell-Schmitt `v1`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Extra R6 v2` `QUALIFIED` (`origin/dev@680e7c92`, `6/6` PASS, `0/930` aborts, `max_r50_01 = 0.7652`, `30/32`) and `Lite R7 v3` `QUALIFIED` (`DMS_V3_PARAMS`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("extra")`, `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges)  
**Seed firewall:** Fresh disjoint development seeds **`EXTRA_R7_DEV_SEEDS_20 = [17511..17530]`** (`dt = 0.05 ms` on **`EXTRA_R7_DT005_SEEDS_6 = [17511..17516]`**; strictly disjoint from `Extra R1–R2` `[17101..17120]`, locked confirmatory `[17127..17134]`, diagnostic `[17135..17138]`, `R3 v1`/`R4 v1` `[17141..17170]`, legacy reserved `[17171..17210]`, and `R1 v2`/`R3 v2–v3`/`R4 v2–v4`/`R5 v1–v2`/`R6 v1–v2` `[17301..17510]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r7_dms_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r7_v1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Zero-Shot Carryover Architecture & Phase 0 Pilot (`[17135..17138]`)

- **Spiking-network controller (`EXTRA_R7_BASE_PARAMS == EXTRA_R6_BASE_PARAMS`):** `kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0` (honored inside `run_extra_dms_trial` instead of the hardcoded `+ 7.0 s` in `lite_r7_dms.py:407`, with exact bitwise parity against `run_adexeph_dms_trial` under `LiteR6Params()`).
- **Working-memory/comparator (`EXTRA_R7_PARAMS == DMS_V3_PARAMS`):** unmodified frozen `Lite R7 v3` defaults (`g_wm_pA = 45.0`, `g_choice_pA = 160.0`, `tau_wm_s = 6.0`, `m_lock = 0.70`, `onset_mode = "schmitt"`, `y_hi = 0.40`, `y_lo = 0.10`, `dwell_steps = 2`, `ref_steps = 10`, `onset_lag_steps = 12`, `g_om_pA = 0.0`).
- **Phase 0 diagnostic pilot (`3` candidates × `8` key DMS conditions × `[17135..17138]` = `96` trials, `186.6 s`):**

| Candidate (`acq_m = 14.0`) | `done` / `ab` | `max_r50` | `maxR` (Hz) | `wm100` / `wmdist` | `cm` / `cnm` | `pfc` | `dpx` | `pair` | `st_bacc` (`TNR`, `TPR`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r6v2_kp320_mg024_kd70_gwm25` | `32/32` / `0` | `0.534` | `24.0` | `0.8755` / `0.8187` | `+0.6949` / `+0.6984` | `+1.875` | `+0.0361` | `1.00` | `0.69` (`0.50`, `0.88`) |
| `r5v2_kp320_mg020_kd55_gwm25` | `32/32` / `0` | `0.690` | `25.5` | `0.8752` / `0.8187` | `+0.6937` / `+0.6969` | `+1.875` | `+0.0295` | `0.88` | `0.69` (`0.50`, `0.88`) |
| **`r6v2_kp320_mg024_kd70_gwm45` (selected)** | **`32/32` / `0`** | `0.565` | **`23.8`** | `0.8755` / `0.8187` | `+0.6850` / **`+0.6987`** | `+1.875` | **`+0.0440`** | **`1.00`** | **`0.81` (`0.62`, `1.00`)** |

All three candidates yielded `0.000` on `NoStim` (`max_m_wm`, `max_d`), `sample_d_max`, and `dist_max_m_wm_other`. `r6v2_kp320_mg024_kd70_gwm45` is pure zero-shot carryover of `EXTRA_R6_BASE_PARAMS` + unmodified `DMS_V3_PARAMS` with lowest `maxR`, highest `dpx`, and highest non-gating `st_bacc` (`0.81`).

## 2. Qualification Gates (`ER7-G1..ER7-G6`, Exact Unchanged `Lite/Mid/Large R7` Thresholds)

Total schedule: `660` `dt = 0.1 ms` main trials (`20 × 33` `DMS_QUAL_CONDITIONS`) + `30` `dt = 0.05 ms` trials (`6 × 5` `DMS_QUAL_DT005_COND_NAMES` on `[17511..17516]`) = `690` total trials.

- **`ER7-G1_closure_determinism_firewall`:** `660/660` done, `0` aborts, `all_finite`, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0`, `eph_cross_area_edges == 0`.
- **`ER7-G2_nostim_silence_no_premature_comp`:** `nostim_max_m_wm < 0.05`, `nostim_max_d < 0.05`, `d100_max_sample_d < 0.05`.
- **`ER7-G3_delay_retention_distractor_immunity`:** `delay_m_wm_sel_d100 > 0.70` (`p_sf < 0.05`), `delay_m_wm_sel_dist > 0.70` (`p_sf < 0.05`), `dist_max_m_wm_other < 0.05`.
- **`ER7-G4_neural_match_nonmatch_comparison`:** `comp_match_d100 > 0.40` (`p_sf < 0.05`), `comp_nonmatch_d100 > 0.40` (`p_sf < 0.05`), `pfc_s_choice_nm_minus_m_d100 > 0.0` (`p_sf < 0.05`).
- **`ER7-G5_unconfounded_behavior_and_ablations`:** `delta_px_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `y_ortho_acc > 0.75`, `nowm_max_d == 0.0`, `ablation_y_nowm > 0.0` (`p_sf < 0.05`), `|y_nowm| < |y_d100| / 2`, `delay_m_wm_sel_y_nocomp > 0.70`, `nocomp_max_d == 0.0`, `ablation_y_nocomp > 0.0` (`p_sf < 0.05`), `|y_nocomp| < |y_d100| / 2`.
- **`ER7-G6_dt005_robustness`:** `30/30` done, `0` aborts, `all_finite`, `max_cell_rate_hz < 40.0`, `dt005_nostim_max_m_wm < 0.05`, `dt005_d100_delay_m_wm_sel > 0.70`.

## 3. Accuracy Reporting & Mechanistic Scope Boundary

- **`accuracy` (gating convention):** reports **paired within-seed discrimination** (`delta_px_nonmatch > delta_px_match` across matched pairs), inherited unchanged from `Lite/Mid/Large R7`.
- **`single_trial_fixed_threshold` (non-gating diagnostic per `TECH_TREE.md` §6):** reports fixed-threshold single-trial classification (`delta_px > 0.0` for Nonmatch, `<= 0.0` for Match; `TPR`, `TNR`, `balanced_acc`) across `y_d100`, `y_d060`, `y_d180`, `y_dist`, `y_nowm`, `y_nocomp`, `y_alpha0`, plus `pfc_s_choice > 0.0` companions on `y_d100` and `y_dist`.
- **Mechanistic boundary:** Evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 450`, `dt = 0.1 ms` spiking network coupled to the strictly causal `m_wm` buffer and multiplicative match/nonmatch comparator, cleared on the environmental `TrialState.ITI` phase cue per `TECH_TREE.md` §6). Does **not** establish spiking-only persistent delay firing, biophysical uniqueness, or biological validation.

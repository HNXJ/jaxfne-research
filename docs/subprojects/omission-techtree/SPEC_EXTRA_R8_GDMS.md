# Pre-Execution Specification: Tier 4 `Extra` — Rung 8 (`fixation gdms`, EGM-GWM `v1`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Extra R7 v1` `QUALIFIED` (`origin/dev@96b84d94`, `6/6` PASS, `0/690` aborts, `max_r_50 = 0.6718`, `31/32`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("extra")`, `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges)  
**Seed firewall:** Fresh disjoint development seeds **`EXTRA_R8_DEV_SEEDS_20 = [17531..17550]`** (`dt = 0.05 ms` on **`EXTRA_R8_DT005_SEEDS_6 = [17531..17536]`**; strictly disjoint from `Extra R1–R2` `[17101..17120]`, locked confirmatory `[17127..17134]`, diagnostic `[17135..17138]`, `R3 v1`/`R4 v1` `[17141..17170]`, legacy reserved `[17171..17210]`, and `R1 v2`/`R3 v2–v3`/`R4 v2–v4`/`R5 v1–v2`/`R6 v1–v2`/`R7 v1` `[17301..17530]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r8_gdms_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r8_v1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Zero-Shot Carryover Architecture & Phase 0 Pilot (`[17135..17138]`)

- **Spiking-network controller (`EXTRA_R8_BASE_PARAMS == EXTRA_R6_BASE_PARAMS == EXTRA_R7_BASE_PARAMS`):** `kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0` (honored inside `run_extra_gdms_trial` instead of hardcoded `+ 7.0 s` in `lite_r8_gdms.py:405`, with exact bitwise parity against `run_adexeph_gdms_trial` under `LiteR6Params()`).
- **Graded working-memory/comparator (`EXTRA_R8_PARAMS == GDMSParams()`):** unmodified frozen `Lite R8` defaults (`g_wm_pA = 45.0`, `g_choice_pA = 160.0`, `tau_r_ctx_s = 0.08`, `bg_margin = 0.20`, `y_hi = 0.40`, `y_lo = 0.10`, `dwell_steps = 2`, `ref_steps = 10`, `onset_lag_steps = 12`, `tau_wm_s = 6.0`, `m_lock = 0.70`, `g_om_pA = 0.0`).
- **Phase 0 diagnostic pilot (`2` candidates × `12` key GDMS conditions × `[17135..17138]` = `96` trials, `217.5 s`):**

| Candidate (`acq_m = 14.0`) | `done` / `ab` | `max_r50` | `maxR` (Hz) | `cos` (`y`, `AC`, `dist`) | `rho` (`d`, `dpx`) | `diag` | `pfc` | `dpx` | `st_bacc` (`TNR`, `TPR`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r6r7_kp320_mg024_kd70_gwm45` (selected)** | **`48/48` / `0`** | `0.495` | `23.8` | `1.000`, `0.976`, `1.000` | **`1.00`, `1.00`** | `+1.359` | `+1.250` | **`+0.0534`** | **`0.88` (`0.75`, `1.00`)** |
| `r6r7_kp320_mg024_kd70_gwm25` | `48/48` / `0` | `0.430` | `23.6` | `1.000`, `0.976`, `1.000` | `1.00`, `1.00` | `+1.418` | `+1.875` | `+0.0426` | `0.75` (`0.75`, `0.75`) |

Both candidates yielded `0.000` on `NoStim` (`max_m_l2`, `max_d`), `sample_d_max`, and `delay_m_other_max`. `g_wm_pA = 45.0` matches `Extra R7 v1` zero-shot with unmodified `GDMSParams()`, stronger `dpx`, and higher non-gating `st_bacc` (`0.88` vs `0.75`).

## 2. Qualification Gates (`ER8-G1..ER8-G6`, Exact Unchanged `Lite/Mid/Large R8` Thresholds)

Total schedule: `600` `dt = 0.1 ms` main trials (`20 × 30` `GDMS_QUAL_CONDITIONS`) + `36` `dt = 0.05 ms` trials (`6 × 6` `GDMS_QUAL_DT005_COND_NAMES` on `[17531..17536]`) = `636` total trials.

- **`ER8-G1_closure_determinism_firewall`:** `600/600` done, `0` aborts, `all_finite`, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0`, `eph_cross_area_edges == 0`.
- **`ER8-G2_nostim_silence_no_premature_comp`:** `nostim_max_m_l2 < 0.05`, `nostim_max_d < 0.05`, `d100_max_sample_d < 0.05`.
- **`ER8-G3_vector_retention_distractor_immunity`:** `cos_ret_y_d100 >= 0.90` (`p_sf < 0.05`), `cos_ret_dist >= 0.90` (`p_sf < 0.05`), `dist_max_m_other < 0.05`, `AC_AC delay_cos_ret_mean >= 0.90`.
- **`ER8-G4_graded_psychometric_and_diagonal`:** `spearman_d_diff >= 0.90`, `comp_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `comp_ac_bd_minus_ac_ac > 0.0` (`p_sf < 0.05`), `pfc_s_choice_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`).
- **`ER8-G5_unconfounded_behavior_and_ablations`:** `spearman_dpx >= 0.80`, `delta_px_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `y_ortho_acc > 0.75`, `nowm_max_d == 0.0`, `ablation_y_nowm > 0.0` (`p_sf < 0.05`), `|y_nowm| < |y_d100| / 2`, `cos_ret_y_nocomp >= 0.90`, `nocomp_max_d == 0.0`, `ablation_y_nocomp > 0.0` (`p_sf < 0.05`), `|y_nocomp| < |y_d100| / 2`.
- **`ER8-G6_dt005_robustness`:** `36/36` done, `0` aborts, `all_finite`, `max_cell_rate_hz < 40.0`, `dt005_nostim_max_m_l2 < 0.05`, `dt005_d100_cos_ret >= 0.90`.

## 3. Accuracy Reporting, Visual Fixes & Mechanistic Scope Boundary

- **`accuracy` (gating):** paired within-seed discrimination (`delta_px_nonmatch > delta_px_match`).
- **`single_trial_fixed_threshold` (non-gating per `TECH_TREE.md` §6):** fixed-threshold single-trial classification (`delta_px > 0.0` and `test_pfc_s_choice > 0.0`).
- **Visual fixes:** Reuses `_plot_extra_r7_v1_spont` (`Extra R8 v1` title, above-axes legend); `V2` places legends cleanly outside `axes[0]` and `axes[2]` and `lower left` on `axes[1]` (fixing `SYNTHESIS_LARGE_R8_GDMS.md` Panel 3 overlap); `V3` displays `95% CI` whiskers on Panel 3.
- **Mechanistic boundary:** Evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-GWM` architecture (`N = 450`, `dt = 0.1 ms` spiking network coupled to the strictly causal continuous-vector `m_wm` buffer cleared on `TrialState.ITI` per `TECH_TREE.md` §6). Does **not** establish spiking-only persistent delay activity, biophysical uniqueness, or biological validation.

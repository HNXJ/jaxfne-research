# Pre-Execution Specification: Tier 3 `Large` — Rung 8 (`fixation gdms`, EGM-GWM `v1`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R7 v1` `QUALIFIED` (`origin/dev@e11889b2`, `6/6` PASS, `0/690` aborts, `max_r_50 = 0.7675`) and `Mid R8 v1` `QUALIFIED` (`6/6` PASS, `0/636` aborts, `rho_d = 1.000`, `rho_dpx = 1.000`, `y_ortho_acc = 0.975`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Reserved disjoint development seeds **`LARGE_R8_DEV_SEEDS_20 = [16281..16300]`** (`dt = 0.05 ms` on `[16281..16286]`; strictly disjoint from `Large R1–R7 v1` `[16101..16280]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, and overflow `[16301..16470]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r8_gdms_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r8_v1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Zero-Tuning Carryover Architecture

- **Spiking-network controller (`LARGE_R8_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS`):** `motor_gain = 0.32`, `kd_sens_pA = 70.0`, `kp_sens_pA = 180.0`, `d_obs_clip = 8.0`, `tau_readout_s = 0.04` (carried forward unchanged from `QUALIFIED` `Large R6 v5` / `Large R7 v1`).
- **Graded DMS working-memory/comparator (`LARGE_R8_PARAMS == MID_R8_PARAMS`):** single delta vs. frozen `GDMSParams()` is `g_wm_pA: 45.0 -> 25.0 pA` (inherited from `QUALIFIED` `Mid R7 v2` / `Mid R8 v1`). All other fields match frozen `GDMSParams()` (`g_choice_pA = 160.0`, `tau_r_ctx_s = 0.08`, `bg_margin = 0.20`, `y_hi = 0.40`, `y_lo = 0.10`, `dwell_steps = 2`, `ref_steps = 10`, `onset_lag_steps = 12`, `tau_wm_s = 6.0`, `m_lock = 0.70`, `g_om_pA = 0.0`).

## 2. Diagnostic Pilot Evidence (`[16135..16138]` × `12` Key GDMS Conditions = `48` Trials, `--cpus 4`, `133.6 s`)

Pilot conditions: `NoStim`, `C_CD000`, `C_CD025`, `C_CD050`, `C_CD075`, `C_CD100`, `AC_AC`, `AC_BD`, `CC_D180`, `CAC_dist`, `CAD_dist`, `Alpha0_CC` (`mg = 0.32`, `kd = 70.0`, `g_wm_pA = 25.0`, `xla_cache_enabled = true`).

| Observable | Pilot Value | Guardrail |
|---|---:|---|
| Completion / aborts / finiteness | `48/48`, `0` aborts, `all_finite = true` | `0` aborts |
| `max_r50` / `max_rate_hz` | `0.6235` / `20.19 Hz` | `< 0.85` / `< 40 Hz` |
| `nostim_max_m_l2` / `nostim_max_d` / `d100_max_sample_d` / `dist_max_m_other` | `0.0` / `0.0` / `0.0` / `0.0` | `< 0.05` |
| `cos_ret_y` / `cos_ret_ac_ac` / `cos_ret_dist` / `cos_ret_d180` / `alpha0_cc_cos_ret` | `1.0000` / `0.9966` / `1.0000` / `1.0000` / `1.0000` | `>= 0.90` |
| `spearman_d_diff` / `spearman_dpx` | `1.000` / `1.000` | `>= 0.90` / `>= 0.80` |
| `comp_nm_minus_m` / `comp_ac_bd_minus_ac_ac` | `+1.3118` / `+1.3909` | `> 0.0` |
| `pfc_s_choice_nm_minus_m` / `delta_px_nm_minus_m` | `+2.5000` / `+0.0645` | `> 0.0` |

- `psych_d_diff` (`lam = [0.00, 0.25, 0.50, 0.75, 1.00]`): `[-0.6129, -0.3614, +0.1878, +0.6508, +0.6990]`.
- `psych_dpx`: `[-0.0257, -0.0185, +0.0225, +0.0385, +0.0388]`.

## 3. Qualification Gates (`LR8-G1..LR8-G6`, Exact Unchanged `Lite R8` / `Mid R8` Thresholds)

Total schedule: `600` `dt = 0.1 ms` main trials (`20 × 30` `GDMS_QUAL_CONDITIONS`, dispatched as `200` balanced 3-condition chunks) + `36` `dt = 0.05 ms` trials (`6 × 6` `GDMS_QUAL_DT005_COND_NAMES` on `[16281..16286]`, dispatched first as single-condition tasks) = `636` total trials.

- **`LR8-G1_closure_determinism_firewall`:** `600/600` done, `0` aborts, `all_finite`, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0`, `eph_cross_area_edges == 0`.
- **`LR8-G2_nostim_silence_no_premature_comp`:** `nostim_max_m_l2 < 0.05`, `nostim_max_d < 0.05`, `d100_max_sample_d < 0.05`.
- **`LR8-G3_vector_retention_distractor_immunity`:** `cos_ret_y_d100 >= 0.90` (`p_sf < 0.05`), `cos_ret_dist >= 0.90` (`p_sf < 0.05`), `dist_max_m_other < 0.05`, `AC_AC delay_cos_ret_mean >= 0.90`.
- **`LR8-G4_graded_psychometric_and_diagonal`:** `spearman_d_diff >= 0.90`, `comp_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `comp_ac_bd_minus_ac_ac > 0.0` (`p_sf < 0.05`), `pfc_s_choice_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`).
- **`LR8-G5_unconfounded_behavior_and_ablations`:** `spearman_dpx >= 0.80`, `delta_px_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `y_ortho_acc > 0.75`, `nowm_max_d == 0.0`, `ablation_y_nowm > 0.0` (`p_sf < 0.05`), `|y_nowm| < |y_d100| / 2`, `cos_ret_y_nocomp >= 0.90`, `nocomp_max_d == 0.0`, `ablation_y_nocomp > 0.0` (`p_sf < 0.05`), `|y_nocomp| < |y_d100| / 2`.
- **`LR8-G6_dt005_robustness`:** `36/36` done, `0` aborts, `all_finite`, `max_cell_rate_hz < 40.0`, `dt005_nostim_max_m_l2 < 0.05`, `dt005_d100_cos_ret >= 0.90`.

## 4. Visualization Self-Improvements & Mechanistic Scope Boundary

- **Visualizations:** Both `V1` (reusing `_plot_large_r7_v1_spont`, `pad=28`) and `V2` Panel 0 (`pad=22`) place legends above the axes (`bbox_to_anchor=(1.0, 1.01)`, `ncol=2`) to eliminate `PFC` spike overlap; `V3` adds `95% CI` whiskers on Panel 3 matching receipt `ci95_high - mean` (fallback `1.96·SE`) with dynamic unclipped `ylim`; `V0` explicitly notes `mg=0.32, kd=70 pA, g_wm=25 pA`.
- **Mechanistic boundary:** Evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-GWM` architecture (`N = 315`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle continuous-vector `m_wm` buffer and cosine/sine similarity comparator). Tests within-model sufficiency and ablation necessity for graded match/nonmatch behavior and 45-degree diagonal generalization — **not** spiking-only persistent delay activity, biophysical uniqueness, or biological validation.

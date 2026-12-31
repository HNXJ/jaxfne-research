# Synthesis: Tier 3 `Large` — Rung 8 (`fixation gdms`, EGM-GWM `v1`, `g_wm_pA = 25.0 pA`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `600/600` `dt=0.1 ms` completed, `0` aborts, `dt=0.05 ms` `36/36` completed with `0` aborts) — **completes Tier 3 `Large` (`R1–R8`, `8/8 QUALIFIED`, `0/2,286` cumulative aborts across `R6 v4 + R6 v5 + R7 v1 + R8 v1`) and unlocks Tier 4 `Extra` (`N = 450`, 10 areas, `jaxfne==0.5.20`).**  
**Pre-exec freeze SHA:** `60aaf7d1` (pushed to `dev` prior to disjoint peer commit `88276a2a`; pre-exec critic `ACCEPT_WITH_NOTES 96/100`, all P2 notes addressed)  
**Parent seal:** `Large R7 v1` `QUALIFIED` (`e11889b2`, `6/6` PASS, `0/690` aborts, `max_r_50 = 0.7675`) and `Mid R8 v1` `QUALIFIED` (`6/6` PASS, `0/636` aborts)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r8_gdms_v1.json`](../../../works/fixation-oglo/data/techtree_large_r8_gdms_v1.json) (`elapsed_s = 1058.93 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `LARGE_R8_DEV_SEEDS_20 = [16281..16300]` (`dt=0.05 ms` on `[16281..16286]`; locked confirmatory `[16127..16134]` untouched)  
**Zero-tuning carryover:** `LARGE_R8_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS` (`motor_gain = 0.32`, `kd_sens_pA = 70.0`) and `LARGE_R8_PARAMS == MID_R8_PARAMS` (single delta vs. frozen `GDMSParams()` is `g_wm_pA: 45.0 -> 25.0 pA`).  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` ephaptic pairs).

## 1. Gate Summary (`LR8-G1..LR8-G6`, Exact Unchanged `Lite R8` / `Mid R8` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `LR8-G1_closure_determinism_firewall` | `PASS` | `600/600` completed, `0` aborts, `all_finite = true`, `max_r_50 = 0.8214` (`< 1.0`), `max_cell_rate_hz = 23.88 Hz` (`< 40.0`), `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR8-G2_nostim_silence_no_premature_comp` | `PASS` | `nostim_max_m_l2 = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `LR8-G3_vector_retention_distractor_immunity` | `PASS` | `cos_ret_y_d100 = 1.0000` (`20/20`, `p_sf = 1.91e-6`), `cos_ret_dist = 1.0000` (`20/20`, `p_sf = 1.91e-6`), `dist_max_m_other = 0.0`, `AC_AC delay_cos_ret_mean = 0.9741` |
| `LR8-G4_graded_psychometric_and_diagonal` | `PASS` | `spearman_d_diff = 1.000`, `comp_nm_minus_m_y_d100 = +1.3274` (`20/20`, `p_sf = 1.91e-6`), `comp_ac_bd_minus_ac_ac = +1.3453` (`20/20`, `p_sf = 1.91e-6`), `pfc_s_choice_nm_minus_m_y_d100 = +2.1042` (`16/20`, `p_sf = 2.67e-4`) |
| `LR8-G5_unconfounded_behavior_and_ablations` | `PASS` | `spearman_dpx = 1.000`, `y_ortho_acc = 1.000` (`40/40`), `delta_px_nm_minus_m_y_d100 = +0.0444` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nowm = +0.0426` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nocomp = +0.0447` (`20/20`, `p_sf = 1.91e-6`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0`, `cos_ret_y_nocomp = 1.0000` (`20/20`, `p_sf = 1.91e-6`) |
| `LR8-G6_dt005_robustness` | `PASS` | `36/36` completed (`[16281..16286]`), `0` aborts, `all_finite = true`, `max_cell_rate_hz = 22.08 Hz`, `nostim_max_m_l2 = 0.0`, `d100_cos_ret = 1.0000` |

## 2. Graded Psychometric Curve, Diagonal Blends & Ablations (Verbatim)

- **Psychometric curve (`lam = [0.00, 0.25, 0.50, 0.75, 1.00]`):**
  - `d_NM - d_M`: `[-0.6340, -0.3241, +0.1693, +0.6466, +0.6934]` (`ρ = 1.000`)
  - `delta_px`: `[-0.0120, -0.0077, +0.0177, +0.0308, +0.0324]` (`ρ = 1.000`)
- **45-degree diagonal blends:** `AC_AC` (`cos_ret = 0.9741`, `d_diff = -0.4949`, `delta_px = -0.0655`, `0` aborts), `AC_C` (`cos_ret = 0.9741`, `d_diff = +0.0329`, `delta_px = -0.0182`, `0` aborts), `AC_BD` (`cos_ret = 0.9741`, `d_diff = +0.8504`, `delta_px = +0.0421`, `0` aborts).
- **Accuracy:** `y_ortho_acc = 1.000`, `y_d060_acc = 1.000`, `y_d180_acc = 1.000`, `y_dist_acc = 0.950`, `y_nowm_acc = 0.475`, `y_nocomp_acc = 0.450`, `y_alpha0_acc = 1.000`.
- **Behavioral contrasts (`delta_px_nm_minus_m`):**
  - `y_d100 = +0.0444` (`95% CI [+0.0399, +0.0490]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_dist = +0.0379` (`95% CI [+0.0260, +0.0499]`, `19/20`, `p_sf = 9.54e-6`)
  - `y_alpha0 = +0.0547` (`95% CI [+0.0482, +0.0612]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_nowm = +0.0018` (`95% CI [+0.0001, +0.0036]`, `10/20`, `p_sf = 0.053341`, marginal preserved null/attenuation)
  - `y_nocomp = -0.0002` (`95% CI [-0.0013, +0.0008]`, `8/20`, `p_sf = 0.661711`)
- **Long-delay & distractor stability:** `CC_D180` (`0` aborts, `max_r_50 = 0.6357`, `delay_m_l2_mean = 0.7653`, `delay_cos_ret_mean = 1.0000`); `CAC_dist` (`0` aborts, `max_r_50 = 0.8214`, `delay_m_l2_mean = 0.8181`, `delay_cos_ret_mean = 1.0000`); `CAD_dist` (`0` aborts, `max_r_50 = 0.5264`, `delay_m_l2_mean = 0.8181`, `delay_cos_ret_mean = 1.0000`).

## 3. Honest Observations, Visual Notes & Mechanistic Scope Boundary

- **Ephaptic check:** As in `Mid R8 v1`, `alpha = 0.0` (`y_alpha0 = +0.0547`) matches or slightly exceeds `alpha = 0.02` (`y_d100 = +0.0444`); lateral ephaptic coupling is preserved without claiming an ephaptic GDMS advantage.
- **Residual `NoWM` contrast:** `y_nowm = +0.0018` (`10/20`, `p_sf = 0.053341`, right-skewed `min = -0.0039`, `max = +0.0124`, explaining why the normal-approx `95% CI [+0.0001, +0.0036]` excludes zero while exact sign-flip `p_sf > 0.05`), well below half of `y_d100` (`0.0222`) with `nowm_max_d = 0.0` and `y_nowm_acc = 0.475`.
- **Visual inspection notes (1-based panel indices):** Both `V1` (`pad=28`) and `V2` Panel 1 (`pad=22`) eliminate `PFC` spike overlap via above-axes legends; `V3` Panel 3 displays crisp unclipped `95% CI` whiskers matching receipt `ci95_high - mean`. Minor cosmetic items logged for Tier 4 `Extra R8`: in `V2` Panel 2 (`seed 16281`), the `lam = 0` match trace exhibits a brief post-test negative dip (`~-0.24` near `4.35 s`); in `V2` Panel 3, the `upper left` legend overlaps the `p_x` trajectory around `1.8–3.0 s` (move `lower right` or above-axes in `Extra R8`).
- **Mechanistic boundary:** Evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-GWM` architecture (`N = 315`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle continuous-vector `m_wm` buffer and cosine/sine similarity comparator). Establishes within-model sufficiency and ablation necessity for graded match/nonmatch behavior and 45-degree diagonal generalization — **not** spiking-only persistent delay activity, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r8_v1_v0_schematic.png`](figures/large_r8_v1_v0_schematic.png)
- `V1`: [`figures/large_r8_v1_v1_spont_raster.png`](figures/large_r8_v1_v1_spont_raster.png)
- `V2`: [`figures/large_r8_v1_v2_closed_loop.png`](figures/large_r8_v1_v2_closed_loop.png)
- `V3`: [`figures/large_r8_v1_v3_atlas.png`](figures/large_r8_v1_v3_atlas.png)

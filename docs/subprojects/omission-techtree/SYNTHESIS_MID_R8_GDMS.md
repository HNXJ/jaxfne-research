# Synthesis: Tier 2 `Mid` — Rung 8 (`fixation gdms`, EGM-GWM `v1`, `g_wm_pA = 25.0 pA`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `600/600` `dt=0.1 ms` completed, `0` aborts, `dt=0.05 ms` `36/36` completed with `0` aborts) — **completes Tier 2 `Mid` (`R1–R8`, `8/8 QUALIFIED`) and unlocks Tier 3 `Large` (`N = 315`, 7 areas, `jaxfne==0.5.20`).**  
**Pre-exec freeze SHA:** `194a2ca9` (`origin/dev`, critic `82e2f1fd` `ACCEPT 98/100`)  
**Parent seal:** `Mid R7 v2` `QUALIFIED` (`172232ee`, `6/6` PASS, `0/660` aborts, critic `ACCEPT 98/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r8_gdms_v1.json`](../../../works/fixation-oglo/data/techtree_mid_r8_gdms_v1.json) (`elapsed_s = 1230.43 s`, `jaxfne==0.5.19` pinned-venv continuity exception)  
**Seeds:** `MID_R8_DEV_SEEDS_20 = [15281..15300]` (`dt=0.05 ms` on `[15281..15286]`; locked confirmatory `[15127..15134]` untouched)  
**Single delta vs. `GDMSParams()`:** `g_wm_pA: 45.0 -> 25.0 pA` (inherited from `Mid R7 v2` `172232ee`).  
**Firewalls:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR8-G1..MR8-G6`, Exact Frozen `Lite R8` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `MR8-G1_closure_determinism_firewall` | `PASS` | `600/600` completed, `0` aborts, `all_finite = True`, `max_r_50 = 0.8803`, `max_cell_rate_hz = 22.24 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `MR8-G2_nostim_silence_no_premature_comp` | `PASS` | `nostim_max_m_l2 = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `MR8-G3_vector_retention_distractor_immunity` | `PASS` | `cos_ret_y_d100 = 0.9999` (`20/20`, `p_sf = 1.91e-6`), `cos_ret_dist = 1.0000` (`20/20`, `p_sf = 1.91e-6`), `dist_max_m_other = 0.0` |
| `MR8-G4_graded_psychometric_and_diagonal` | `PASS` | `spearman_d_diff = 1.000`, `spearman_dpx = 1.000`, `comp_nm_minus_m_y_d100 = +1.2692` (`20/20`, `p_sf = 1.91e-6`), `comp_ac_bd_minus_ac_ac = +1.3062` (`20/20`, `p_sf = 1.91e-6`), `pfc_s_choice_nm_minus_m_y_d100 = +0.9167` (`15/20`, `p_sf = 0.014091`) |
| `MR8-G5_unconfounded_behavior_and_ablations` | `PASS` | `y_ortho_acc = 0.975`, `delta_px_nm_minus_m_y_d100 = +0.0522` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nowm = +0.0539` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nocomp = +0.0538` (`20/20`, `p_sf = 1.91e-6`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0` |
| `MR8-G6_dt005_robustness` | `PASS` | `36/36` completed (`[15281..15286]`), `0` aborts, `max_cell_rate_hz = 20.38 Hz`, `nostim_max_m_l2 = 0.0`, `d100_cos_ret = 1.0000` |

## 2. Graded Psychometric Curve, Diagonal Blends & Stability (Verbatim)

- **Psychometric curve (`lam = [0.00, 0.25, 0.50, 0.75, 1.00]`):**
  - `d_NM - d_M`: `[-0.5809, -0.3709, +0.1547, +0.6261, +0.6883]` (`ρ = 1.000`)
  - `delta_px`: `[-0.0159, -0.0118, +0.0172, +0.0341, +0.0363]` (`ρ = 1.000`)
- **45-degree diagonal blends:** `AC_AC` (`cos_ret = 0.9760`, `d_diff = -0.4835`, `delta_px = -0.0600`), `AC_C` (`cos_ret = 0.9760`, `d_diff = -0.0106`, `delta_px = -0.0020`), `AC_BD` (`cos_ret = 0.9760`, `d_diff = +0.8226`, `delta_px = +0.0920`).
- **Accuracy:** `y_ortho_acc = 0.975`, `y_d060_acc = 1.000`, `y_d180_acc = 1.000`, `y_dist_acc = 1.000`, `y_nowm_acc = 0.325`, `y_nocomp_acc = 0.525`, `y_alpha0_acc = 1.000`.
- **Behavioral contrasts (`delta_px_nm_minus_m`):** `y_d100 = +0.0522` (`20/20`, `p_sf = 1.91e-6`), `y_dist = +0.0699` (`20/20`, `p_sf = 1.91e-6`), `y_alpha0 = +0.0665` (`20/20`, `p_sf = 1.91e-6`), `y_nowm = -0.0016` (`7/20`, `p_sf = 0.268633`), `y_nocomp = -0.0016` (`9/20`, `p_sf = 0.546906`).
- **Retention & `CC_D180` stability:** `cos_ret_y_nocomp = 0.9999` (`20/20`, `p_sf = 1.91e-6`); `CC_D180`: `0` aborts, `max_r_50 = 0.7689`, `delay_m_l2_mean = 0.7663`, `delay_cos_ret_mean = 1.0000`; `CAC_dist`: `0` aborts, `delay_m_l2_mean = 0.8191`, `delay_cos_ret_mean = 1.0000`.

## 3. Mechanistic Scope & Boundary

This rung evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-GWM` architecture (`N = 225`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle continuous-vector `m_wm` buffer and cosine/sine similarity comparator). It establishes within-model sufficiency and ablation necessity for graded match/nonmatch behavior and 45-degree diagonal generalization — **not** spiking-only endogenous persistent delay activity, biophysical uniqueness, or biological validation. *(Minor visual caption note: `mid_r8_v0_schematic.png` subtitle reads `"Frozen GDMSParams (Lite R8)"` without noting the inherited `g_wm_pA = 25.0 pA` override; exact params are logged in the receipt and `SPEC_MID_R8_GDMS.md`.)*

## 4. Visualizations

- `V0`: [`figures/mid_r8_v0_schematic.png`](figures/mid_r8_v0_schematic.png)
- `V1`: [`figures/mid_r8_v1_spont_raster.png`](figures/mid_r8_v1_spont_raster.png)
- `V2`: [`figures/mid_r8_v2_closed_loop.png`](figures/mid_r8_v2_closed_loop.png)
- `V3`: [`figures/mid_r8_v3_atlas.png`](figures/mid_r8_v3_atlas.png)

# Synthesis: Tier 4 `Extra` — Rung 8 (`fixation gdms`, EGM-GWM `v1`) — **`QUALIFIED`**

**Date:** 2027-01-01  
**Author:** HN  
**Verdict:** **`QUALIFIED`** (**`6/6` gates PASS**, `600/600` `dt = 0.1 ms` + `36/36` `dt = 0.05 ms` completed, **`0/636` aborts**, `max_r_50 = 0.7121`, `repeat_diff = 0.0`; zero-shot carryover on first execution) — **completes Tier 4 `Extra` (`R1–R8`, `8/8 QUALIFIED`, `0/2,586` cumulative aborts across `R6 v1 + R6 v2 + R7 v1 + R8 v1`) and completes all 4 tiers × 8 rungs of the Multi-Area Laminar `AdexEph TFNE` Omission Technology Tree (`32 / 32`, `100%`).**  
**Pre-exec freeze SHA:** `41670ab6` (parent `Extra R7 v1` `QUALIFIED` at `96b84d94`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 450` across `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `7820` ephaptic pairs, `0` cross-area ephaptic edges)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r8_gdms_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r8_gdms_v1.json) (`elapsed_s = 1203.54 s`, strict JSON with zero `NaN`/`Infinity`)  
**Seeds:** `EXTRA_R8_DEV_SEEDS_20 = [17531..17550]` (`dt = 0.05 ms` on `[17531..17536]`; locked confirmatory `[17127..17134]` untouched)  
**Zero-shot carryover:** `EXTRA_R8_BASE_PARAMS == EXTRA_R6_BASE_PARAMS == EXTRA_R7_BASE_PARAMS` (`kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0`) + unmodified frozen `GDMSParams()` (`g_wm_pA = 45.0`, `g_choice_pA = 160.0`, `g_om_pA = 0.0`).  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`ER8-G1..ER8-G6`, Exact Unchanged `Lite/Mid/Large R8` Thresholds)

| Gate | Status | Evidence (`n = 20`, `[17531..17550]`) |
|---|---|---|
| `ER8-G1_closure_determinism_firewall` | **`PASS`** | `600/600` completed, **`0` aborts**, `all_finite = true`, `max_r_50 = 0.7121`, `max_cell_rate_hz = 25.92 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `ER8-G2_nostim_silence_no_premature_comp` | **`PASS`** | `nostim_max_m_l2 = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `ER8-G3_vector_retention_distractor_immunity` | **`PASS`** | `cos_ret_y_d100 = 0.9996` (`20/20`, `p_sf = 1.91e-6`), `cos_ret_dist = 1.0000` (`20/20`, `p_sf = 1.91e-6`), `dist_max_m_other = 0.0`, `AC_AC delay_cos_ret_mean = 0.9456` |
| `ER8-G4_graded_psychometric_and_diagonal` | **`PASS`** | `spearman_d_diff = 1.000`, `comp_nm_minus_m_y_d100 = +1.2935` (`20/20`, `p_sf = 1.91e-6`), `comp_ac_bd_minus_ac_ac = +1.2645` (`20/20`, `p_sf = 1.91e-6`), `pfc_s_choice_nm_minus_m_y_d100 = +1.1875` (`13/20`, `p_sf = 0.01459`) |
| `ER8-G5_unconfounded_behavior_and_ablations` | **`PASS`** | `spearman_dpx = 1.000`, `y_ortho_acc = 1.000`, `delta_px_nm_minus_m_y_d100 = +0.0405` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nowm = +0.0418` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nocomp = +0.0414` (`20/20`, `p_sf = 1.91e-6`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0`, `cos_ret_y_nocomp = 0.9996` (`20/20`) |
| `ER8-G6_dt005_robustness` | **`PASS`** | `36/36` completed (`[17531..17536]`), `0` aborts, `all_finite = true`, `max_cell_rate_hz = 24.72 Hz`, `nostim_max_m_l2 = 0.0`, `d100_cos_ret = 1.0000` |

## 2. Graded Psychometric Curve, 45° Blends & Accuracy Distinction

- **Psychometric curve (`lam = [0.00, 0.25, 0.50, 0.75, 1.00]`):**
  - `d_NM - d_M`: `[-0.5951, -0.1792, +0.1863, +0.6683, +0.6985]` (`ρ = 1.000`)
  - `delta_px`: `[-0.0210, -0.0122, +0.0124, +0.0187, +0.0195]` (`ρ = 1.000`)
- **45-degree diagonal blends:** `AC_AC` (`cos = 0.9456`, `d_diff = -0.4056`, `delta_px = -0.0404`, `0` aborts), `AC_C` (`cos = 0.9456`, `d_diff = +0.1055`, `delta_px = -0.0081`, `0` aborts), `AC_BD` (`cos = 0.9456`, `d_diff = +0.8589`, `delta_px = +0.0383`, `0` aborts).
- **Paired within-seed discrimination (`accuracy`, gating convention):**
  - `y_ortho_acc = 1.000`, `y_d060_acc = 0.950`, `y_d180_acc = 0.900`, `y_dist_acc = 0.950`, `y_nowm_acc = 0.325`, `y_nocomp_acc = 0.375`, `y_alpha0_acc = 1.000`.
- **Single-trial fixed-threshold balanced accuracy (`single_trial_fixed_threshold`, non-gating per `TECH_TREE.md` §6, `NM > 0.0`, `M <= 0.0`):**

| Split | Metric | `TNR` (`n_match`) | `TPR` (`n_nonmatch`) | `balanced_acc` |
|---|---|---:|---:|---:|
| `y_d100` | `delta_px` | `0.8500` (`40`) | `0.7750` (`40`) | **`0.8125`** |
| `y_d060` | `delta_px` | `0.6000` (`20`) | `0.9000` (`20`) | `0.7500` |
| `y_d180` | `delta_px` | `0.8000` (`20`) | `0.6500` (`20`) | `0.7250` |
| `y_dist` | `delta_px` | `0.6000` (`20`) | `0.7500` (`20`) | `0.6750` |
| `y_nowm` | `delta_px` | `0.6250` (`40`) | `0.3250` (`40`) | `0.4750` |
| `y_nocomp` | `delta_px` | `0.6250` (`40`) | `0.3000` (`40`) | `0.4625` |
| `y_alpha0` | `delta_px` | `0.7500` (`20`) | `0.9000` (`20`) | `0.8250` |
| `y_d100` | `test_pfc_s_choice` | `0.6750` (`40`) | `0.4750` (`40`) | `0.5750` |
| `y_dist` | `test_pfc_s_choice` | `0.7000` (`20`) | `0.4000` (`20`) | `0.5500` |

## 3. Contrasts, Honest Observations & Mechanistic Scope Boundary (`n = 20`, Exact `2^20` Sign-Flip)

Note: shared `_summary_stats` uses Wald `z = 1.96` rather than `t_{0.975,19} = 2.0930` for `ci95_low`/`ci95_high`; no gate reads `ci95` (note `cos_ret_y_d100` / `cos_ret_y_nocomp` Wald upper CI clips past `1.0` to `+1.000366`).

- **Behavioral contrasts (`delta_px_nm_minus_m`):**
  - `y_d100 = +0.040456` (`SD 0.010203`, `CI95 [+0.035984, +0.044928]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_dist = +0.036645` (`SD 0.021907`, `CI95 [+0.027044, +0.046247]`, `19/20`, `p_sf = 3.81e-6`)
  - `y_alpha0 = +0.048424` (`SD 0.014700`, `CI95 [+0.041982, +0.054867]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_nowm = -0.001375` (`SD 0.004099`, `CI95 [-0.003171, +0.000421]`, `10/20`, `p_sf = 0.1587`, NS)
  - `y_nocomp = -0.000956` (`SD 0.003910`, `CI95 [-0.002670, +0.000758]`, `11/20`, `p_sf = 0.3020`, NS)
- **Ablations & long-delay stability:** `ablation_y_nowm = +0.041831` (`20/20`, `p_sf = 1.91e-6`); `ablation_y_nocomp = +0.041412` (`20/20`, `p_sf = 1.91e-6`); `CC_D180` (`0` aborts, `max_r_50 = 0.6041`, `m_l2 = 0.7664`, `cos = 1.0000`); `CAC_dist` (`0` aborts, `max_r_50 = 0.5704`, `m_l2 = 0.8193`, `cos = 1.0000`); `CAD_dist` (`0` aborts, `max_r_50 = 0.4141`, `m_l2 = 0.8193`, `cos = 1.0000`).
- **Honest observations:**
  - **Ephaptic check:** `y_alpha0 = +0.0484` slightly exceeds `y_d100 = +0.0405` (`y_alpha0_acc = 1.000`, `st_bacc = 0.8250`); no ephaptic GDMS advantage is claimed.
  - **Single-trial `PFC(S)` readout:** While `delta_px` achieves `st_bacc = 0.8125` on `y_d100`, single-trial `test_pfc_s_choice > 0.0` achieves only `0.5750` (`y_dist: 0.5500`), reflecting noisy single-trial PFC spike counts within the short choice window.
  - **Single-seed sample-`D` residual:** `D_DC000..D_DC100`, `NoComp_DD`, and `NoComp_DC` show `delay_m_other_max = 0.1517` in 1/20 seeds (`delay_cos_ret_mean = 0.9992`, `cos_ret_y_d100.min = 0.9924`); `CAC_dist`, `CAD_dist`, `C_CD*`, and `AC_*` are exact `0.0` (`ER8-G3` `dist_max_m_other = 0.0`).
  - **Single-seed `V2` visual notes:** In `seed = 17531`, Panel 2 shows brief post-test negative dips on `d_M - d_NM (lam=0)` (`~4.2–4.8 s`) and a small pre-delay `d_NM - d_M` blip (`~3.35 s`); Panel 3 shows a late single-seed bounce on `p_x (lam=0.00 Match)` (`~4.6–4.9 s`).
- **Mechanistic boundary:** Evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-GWM` architecture (`N = 450`, `dt = 0.1 ms` spiking network coupled to the strictly causal continuous-vector `m_wm` buffer cleared on `TrialState.ITI` per `TECH_TREE.md` §6). Establishes within-model sufficiency and ablation necessity for graded match/nonmatch behavior and 45-degree diagonal generalization — **not** spiking-only persistent delay activity, biophysical uniqueness, or biological validation.

## 4. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/extra_r8_v1_v0_schematic.png`](figures/extra_r8_v1_v0_schematic.png) — 10-area schematic (Tol wine `#882255` for `TE`, `kp=320, mg=0.24, kd=70 pA, acq_m=14 s, g_wm=45 pA, g_choice=160 pA, cos/sin comp, g_om=0`; `0 cross-area / 7820 pairs`).
- **V1:** [`figures/extra_r8_v1_v1_spont_raster.png`](figures/extra_r8_v1_v1_spont_raster.png) — 1.0 s spontaneous raster (`Extra R8 v1` title, `seed = 17531`, `max = 14.0 Hz`, `v_corr = 0.3616`, above-axes legend).
- **V2:** [`figures/extra_r8_v1_v2_closed_loop.png`](figures/extra_r8_v1_v2_closed_loop.png) — Closed-loop graded `C` vs `(1-lam)C+lamD` (`seed = 17531`, `aborts=0/0/0`, clean non-overlapping legends on all 3 panels including `axes[2]` above-axes legend).
- **V3:** [`figures/extra_r8_v1_v3_atlas.png`](figures/extra_r8_v1_v3_atlas.png) — 3-panel atlas (`passed=True`, `seeds=17531..17550`, `rho=1.00/1.00`, `45-deg Blends cos=0.95`, `±95% CI` whiskers on Panel 3).

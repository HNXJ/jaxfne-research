# Synthesis: Tier 4 `Extra` — Rung 6 (`fixation fourglo`, EGM `v1`) — **`PARTIAL_NEGATIVE`**

**Date:** 2027-01-01  
**Author:** HN  
**Verdict:** **`PARTIAL_NEGATIVE`** (`5/6` gates `True`; sole miss `ER6-G2_adaptation_lo_sstd` due to `expch_lo_sstd_ablation = +1.9097 Hz`, `12/20`, `p_sf = 0.1023 >= 0.05`; zero threshold relaxation; preserved immutably before any single-delta successor)  
**Freeze commit:** `40a6e04b` (parent baseline `Extra R5 v2` `QUALIFIED` at `7871d6fd`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 450` across `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `7820` ephaptic pairs, `0` cross-area ephaptic edges)  
**Seeds:** `EXTRA_R6_DEV_SEEDS_20 = [17431..17450]` (`n = 20`; `dt = 0.05 ms` on `[17431..17436]`; locked confirmatory `[17127..17134]` untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r6_fourglo_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r6_fourglo_v1.json) (`elapsed_s = 1702.54 s`, strict JSON with zero `NaN`/`Infinity`)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen Configuration

- Inherits frozen `EGMParams()` (unchanged vs `Lite R6 v4`, `Mid R6`, and `Large R6 v1–v5`): `V1(M)` afferent, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, `x_static_nostd = 0.65`.
- Controller selected on unused diagnostic seeds `[17135..17138]`: `kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0`.
- **Receipt metadata note:** `r4_max_total_s` records the `ExtraR4Params` field value (`30.6 s`, based on `16.6 s` active duration); inside `run_extra_fourglo_egm_trial`, `acq_margin_s = r4.max_total_s - r4.active_duration_s = 14.0 s` is added to the FourGLO active duration (`n_active = 835`, `16.7 s`), giving `30.7 s` total timeout.

## 2. Gate Summary (`ER6-G1..ER6-G6`, Exact Unchanged `Lite/Mid/Large R6` Thresholds)

| Gate | Key evidence (`n = 20`, `[17431..17450]`) | Status |
|---|---|---|
| `ER6-G1_closure_determinism_firewall` | `300/300` `dt = 0.1 ms` completed (`incomplete_by_cond = {}`), `0/300` aborts across all `15` conditions, `all_finite_01 = true`, `max_r50_01 = 0.8288 < 1.0`, `max_rate_01_hz = 15.96 Hz < 40`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` | **PASS** |
| `ER6-G2_adaptation_lo_sstd` | `expch_lo_v1_ch = +2.8125 Hz` (`15/20`, `p_sf = 0.00175 < 0.05`, PASS); **sole miss:** `expch_lo_sstd_ablation = +1.9097 Hz` (`12/20`, `SD = 5.0121`, `p_sf = 0.1023 >= 0.05`) | **FAIL** |
| `ER6-G3_context_selectivity_nostim` | `t_selectivity_aaab = +0.4851` (`20/20`, `p_sf = 1.91e-6`), `t_ab_vs_nostim = +0.4917` (`20/20`, `p_sf = 1.91e-6`), `nostim_yh_max_ev = 0.0 < 0.05`, `nostim_e_sum_ev = 0.0 < 0.05` | **PASS** |
| `ER6-G4_go_dissociation_noctx` | `rep_go_pfc = +3.7413` (`16/20`, `p_sf = 4.58e-5`), `rep_go_ctx_ablation = +3.6111` (`16/20`, `p_sf = 5.34e-5`), `nov_go_pfc = +7.2483` (`17/20`, `p_sf = 1.53e-5`), `nov_go_ctx_ablation = +6.9097` (`18/20`, `p_sf = 1.14e-5`) Hz | **PASS** |
| `ER6-G5_dt005_robustness` | `30/30` completed (`[17431..17436]`), `0` aborts, `all_finite_005 = true`, `max_rate_005_hz = 15.73 Hz < 40`, `dt005_t_selectivity = +0.4648 > 0`, `dt005_nostim_yh_max_ev = 0.0 < 0.05` | **PASS** |
| `ER6-G6_ephaptic_audit_and_viz` | All 4 `V0–V3` PNGs saved and visually inspected | **PASS** |

## 3. Primary Contrasts & Holm–Bonferroni (`n = 20`, exact `2^20` two-sided sign-flip `p_sf`)

Note: shared `_summary_stats` uses Wald `z = 1.96` rather than `t_{0.975,19} = 2.0930` for `ci95_low`/`ci95_high` (`_T_CRIT_95` in `lite_r1_fixation.py` defines `df = 1..10`); no gate reads `ci95`. Under exact `t_{0.975,19}`, `expch_lo_v1_matched` CI widens from `[-1.5774, -0.0371]` to `[-1.6297, +0.0151]` (consistent with `p_sf = 0.05338 >= 0.05`).

| Contrast | Mean (SD) | SE | Wald 95% CI | `n_pos` | `p_sf` |
|---|---:|---:|---:|---:|---:|
| `expch_lo_v1_ch` (Hz) | `+2.8125` (`3.3530`) | `0.7498` | `[+1.3430, +4.2820]` | `15/20` | `0.00175` |
| `expch_lo_v1_ch_nostd` (Hz) | `+0.9028` (`2.8240`) | `0.6315` | `[-0.3349, +2.1404]` | `8/20` | `0.1895` |
| `expch_lo_sstd_ablation` (Hz) | `+1.9097` (`5.0121`) | `1.1207` | `[-0.2869, +4.1064]` | `12/20` | `0.1023` |
| `pure_ssa_v1_ch` (Hz) | `+2.4653` (`4.1635`) | `0.9310` | `[+0.6406, +4.2900]` | `15/20` | `0.01868` |
| `pure_ssa_v1_ch_nostd` (Hz) | `+1.1806` (`3.0736`) | `0.6873` | `[-0.1665, +2.5276]` | `12/20` | `0.1091` |
| `pure_ssa_sstd_ablation` (Hz) | `+1.2847` (`4.9786`) | `1.1133` | `[-0.8972, +3.4667]` | `13/20` | `0.2965` |
| `expch_lo_v1_matched` (Hz) | `-0.8073` (`1.7572`) | `0.3929` | `[-1.5774, -0.0371]` | `5/20` | `0.05338` |
| `t_selectivity_aaab` | `+0.4851` (`0.1653`) | `0.0370` | `[+0.4127, +0.5575]` | `20/20` | `1.91e-6` |
| `t_ab_vs_nostim` | `+0.4917` (`0.1645`) | `0.0368` | `[+0.4196, +0.5638]` | `20/20` | `1.91e-6` |
| `rep_go_pfc` (Hz) | `+3.7413` (`2.7860`) | `0.6230` | `[+2.5203, +4.9624]` | `16/20` | `4.58e-5` |
| `rep_go_pfc_lag4` (Hz, companion) | `+1.1024` (`2.1854`) | `0.4887` | `[+0.1447, +2.0602]` | `15/20` | `0.03991` |
| `rep_go_pfc_noctx` (Hz) | `+0.1302` (`1.0536`) | `0.2356` | `[-0.3315, +0.5920]` | `8/20` | `0.6608` |
| `rep_go_ctx_ablation` (Hz) | `+3.6111` (`2.7815`) | `0.6220` | `[+2.3920, +4.8302]` | `16/20` | `5.34e-5` |
| `nov_go_pfc` (Hz) | `+7.2483` (`4.7378`) | `1.0594` | `[+5.1718, +9.3247]` | `17/20` | `1.53e-5` |
| `nov_go_pfc_lag4` (Hz, companion) | `+3.2812` (`2.1522`) | `0.4812` | `[+2.3380, +4.2245]` | `17/20` | `3.05e-5` |
| `nov_go_pfc_noctx` (Hz) | `+0.3385` (`0.7975`) | `0.1783` | `[-0.0110, +0.6881]` | `9/20` | `0.09961` |
| `nov_go_ctx_ablation` (Hz) | `+6.9097` (`4.3912`) | `0.9819` | `[+4.9852, +8.8342]` | `18/20` | `1.14e-5` |
| `nov_go_vs_dbac` (Hz) | `+6.9792` (`5.1008`) | `1.1406` | `[+4.7436, +9.2147]` | `16/20` | `6.48e-5` |
| `rep_go_pfc_s` (Hz) | `+5.7292` (`4.2582`) | `0.9522` | `[+3.8629, +7.5954]` | `16/20` | `6.10e-5` |
| `nov_go_pfc_s` (Hz) | `+10.9635` (`7.4380`) | `1.6632` | `[+7.7037, +14.2234]` | `15/20` | `6.10e-5` |
| `ephaptic_aaab` (Hz) | `+0.0434` (`2.5215`) | `0.5638` | `[-1.0617, +1.1485]` | `10/20` | `0.9499` |
| `ephaptic_aaac` (Hz) | `-0.8594` (`6.0743`) | `1.3583` | `[-3.5216, +1.8028]` | `10/20` | `0.5423` |

- **Holm–Bonferroni (`m = 4`):** `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 6.10e-5`; `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 1.37e-4`; `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 0.03735`; `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.05338`.

## 4. Root Cause, Preserved Residuals, and Power Estimate

- **Exact root cause of `PARTIAL_NEGATIVE`:** Under `n = 20`, `expch_lo_v1_ch` passed (`+2.8125 Hz, p_sf = 0.00175`), `NoSTD` collapsed the mean to `+0.9028 Hz` (`p_sf = 0.1895`, NS), and `expch_lo_sstd_ablation` had positive mean `+1.9097 Hz` (`12/20`) but large seed-to-seed variance (`SD = 5.0121 Hz`, paired Cohen's `d = 0.381`), yielding `p_sf = 0.1023 >= 0.05` — the same underpowered `sSTD` ablation pattern observed in `Large R6 v4` before `v5`.
- **Two-sided normal-approximation power estimate at `d = 0.381`, `alpha = 0.05` (`DERIVED`):** `n_for_80pct ≈ 55`, `n_for_90pct ≈ 73` (`n = 60` gives `83.9%` normal-approx power; exact `t`/sign-flip power is ~1–2% lower, and `d` itself is estimated from `n = 20`). Note that `n = 40` (`67.4%`) would remain below 80% power if the true standardized effect is near `d = 0.381`, so a single-delta power successor should pre-register `n = 60` (`[17451..17510]`, deterministic Phipson–Smyth MC sign-flip `B = 100,000, seed = 20270101`).
- **Preserved residuals & nulls:**
  - `expch_lo_v1_matched = -0.8073 Hz` (`5/20`, `p_sf = 0.05338`, negative direction on area-averaged `V1`, mirroring `Large R6 v5`'s `-0.417 Hz`).
  - `pure_ssa_sstd_ablation = +1.2847 Hz` (`13/20`, `p_sf = 0.2965`, NS).
  - `aaab_pre_p4_yhat = 0.6561`, `aaab_max_p3_eneg = 0.1168`; `NoStim` `T_row0_mean = [0, 0, 0, 0]`, `yhat_max_ev = 0.0`, `eprev_sum_ev = 0.0`, `err_mean = 0.1485`, `x_syn_mean_active = 0.9468`.
  - `AAAB_std` `err_mean = 0.2008`, `x_syn_mean_active = 0.8389`, `T_row0_mean = [0.0155, 0.4917, 0.0031, 0.0011]`.
  - `AAAA_rep_go` `err_mean = 0.2024`, `x_syn_mean_active = 0.8400`, `T_row0_mean = [0.0779, 0.3582, 0.0031, 0.0017]`.
  - Both ephaptic contrasts are NS (`ephaptic_aaab = +0.0434 Hz, p_sf = 0.9499`; `ephaptic_aaac = -0.8594 Hz, p_sf = 0.5423`).
  - Both lag-aligned (`ev_lag`, `EXTRA_R3_AREA_LAG_STEPS`) PFC GO companions stay positive and significant (`rep_go_pfc_lag4 = +1.1024 Hz, p_sf = 0.03991`; `nov_go_pfc_lag4 = +3.2812 Hz, p_sf = 3.05e-5`).

## 5. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/extra_r6_v0_schematic.png`](figures/extra_r6_v0_schematic.png) — 10-area `S/M/D` schematic (Tol wine `#882255` for `TE`, `kp=320, mg=0.24, kd=70 pA`, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`) and block-diagonal ephaptic kernel (`0 cross-area / 7820 pairs`).
- **V1:** [`figures/extra_r6_v1_spont_raster.png`](figures/extra_r6_v1_spont_raster.png) — 1.0 s spontaneous 10-area raster (`seed = 17431`, `max = 14.0 Hz`, `v_corr = 0.3168`).
- **V2:** [`figures/extra_r6_v2_closed_loop.png`](figures/extra_r6_v2_closed_loop.png) — Continuous closed-loop FourGLO `AAAC_nov_go` demo (`seed = 17431`, `aborts = 0`, `pad = 28`, gaze `r < 1.0` throughout).
- **V3:** [`figures/extra_r6_v3_atlas.png`](figures/extra_r6_v3_atlas.png) — Multi-seed 10-area FourGLO atlas (`passed = False`, `seeds = 17431..17450`, `n = 20`; Panel C y-label prints inherited `t=830`, while `egm.T_mat` is recorded at trial end, `n_active = 835`).

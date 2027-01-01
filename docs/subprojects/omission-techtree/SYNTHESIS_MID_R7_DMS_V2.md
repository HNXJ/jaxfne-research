# Synthesis: Tier 2 `Mid` — Rung 7 `v2` (`fixation dms`, Single-Delta `g_wm_pA = 25.0 pA`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `660/660` `dt=0.1 ms` completed, `0` aborts, `max_r_50 = 0.7904`, `dt=0.05 ms` `30/30` completed with `0` aborts)  
**Pre-exec freeze SHA:** `fe263c20` (`origin/dev`, critic `12919bdb` `ACCEPT 99/100`)  
**Parent seal:** `Mid R7 v1` `PARTIAL_NEGATIVE` (`6aa5c9b9`, `5/6` PASS, `659/660`, `1` abort in `CC_D180`, critic `ACCEPT 97/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r7_dms_v2.json`](../../../works/fixation-oglo/data/techtree_mid_r7_dms_v2.json) (`elapsed_s = 1352.90 s`, `jaxfne==0.5.19` pinned-venv continuity exception)  
**Seeds:** `MID_R7_V2_DEV_SEEDS_20 = [15301..15320]` (`dt=0.05 ms` on `[15301..15306]`; locked confirmatory `[15127..15134]` untouched)  
**Single principal delta vs. `v1`:** `g_wm_pA: 45.0 -> 25.0 pA` (`g_choice_pA = 160.0 pA` and all other `DMS_V3_PARAMS` / `LiteR6Params` fields unchanged).  
**Firewalls:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR7-G1..MR7-G6`, Exact Frozen `Lite R7 v3` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `MR7-G1_closure_determinism_firewall` | `PASS` | `660/660` completed, `0` aborts, `all_finite = True`, `max_r_50 = 0.7904` (`CC_D180`; down from `0.9953` in `v1`), `max_cell_rate_hz = 21.84 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `MR7-G2_nostim_silence_no_premature_comp` | `PASS` | `nostim_max_m_wm = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `MR7-G3_delay_retention_distractor_immunity` | `PASS` | `delay_m_wm_sel_d100 = +0.8754` (`20/20`, `p_sf = 1.91e-6`); `delay_m_wm_sel_dist = +0.8190` (`20/20`, `p_sf = 1.91e-6`); `dist_max_m_wm_other = 0.0` |
| `MR7-G4_neural_match_nonmatch_comparison` | `PASS` | `comp_match_d100 = +0.6582` (`20/20`, `p_sf = 1.91e-6`); `comp_nonmatch_d100 = +0.6930` (`20/20`, `p_sf = 1.91e-6`); `pfc_s_choice_nm_minus_m_d100 = +1.4063` (`18/20`, `p_sf = 1.14e-5`) |
| `MR7-G5_unconfounded_behavior_and_ablations` | `PASS` | `y_ortho_acc = 0.975`, `delta_px_nm_minus_m_y_d100 = +0.0671` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nowm = +0.0678` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nocomp = +0.0661` (`20/20`, `p_sf = 1.91e-6`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0` |
| `MR7-G6_dt005_robustness` | `PASS` | `30/30` completed (`[15301..15306]`), `0` aborts, `max_cell_rate_hz = 20.75 Hz`, `nostim_max_m_wm = 0.0`, `d100_delay_m_wm_sel = +0.8742` |

## 2. Accuracy, Contrasts & `v1 -> v2` Comparison (Verbatim)

- **Accuracy:** `y_ortho_acc = 0.975`, `d100_all_pairs = 0.7375`, `y_d060_acc = 1.000`, `y_d180_acc = 0.950`, `y_dist_acc = 0.950`, `y_nowm_acc = 0.425`, `y_nocomp_acc = 0.425`, `y_alpha0_acc = 1.000`.
- **Behavioral contrasts (`delta_px_nm_minus_m`):** `d100 = +0.0428` (`20/20`, `p_sf = 1.91e-6`), `y_d100 = +0.0671` (`20/20`, `p_sf = 1.91e-6`), `y_d060 = +0.0616` (`20/20`, `p_sf = 1.91e-6`), `y_d180 = +0.0611` (`20/20`, `p_sf = 1.91e-6`), `y_dist = +0.0564` (`19/20`, `p_sf = 3.81e-6`), `y_nowm = -0.0007` (`6/20`, `p_sf = 0.732649`), `y_nocomp = +0.0010` (`9/20`, `p_sf = 0.444387`), `y_alpha0 = +0.0693` (`20/20`, `p_sf = 1.91e-6`).
- **Retention & `CC_D180` stability:** `delay_m_wm_sel_y_nocomp = +0.8753` (`20/20`, `p_sf = 1.91e-6`); `CC_D180`: `0` aborts, `max_r_50 = 0.7904`, `delay_m_wm_s_mean = 0.7663` (`> m_lock = 0.70`); `BB_D100`: `max_r_50 = 0.7030`; `CC_D100`: `max_r_50 = 0.7253`; `NoStim`: `max_r_50 = 0.6275`; `NoWM_CC`: `max_r_50 = 0.6275`; `NoComp_CC`: `max_r_50 = 0.7384`.
- **Negative/baseline spiking-delay finding (reported honestly):** `delay_pfc_m_sel_d100 = -0.4405 Hz` (`5/20` positive, `p_sf = 0.003044`), vs. `+0.0655 Hz` (`11/20`, `p_sf = 0.722`) in `v1`. Note that negative `delay_pfc_m_sel_mean` is already present in `NoStim` (`-0.3413 Hz`) and `NoWM_CC` (`-0.6190 Hz`), reflecting baseline/channel rate asymmetry rather than `m_wm`-driven persistent excitatory delay firing.

## 3. Mechanistic Scope & Boundary

As in `v1`, this qualification establishes within-model sufficiency and ablation necessity for the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 225`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle `m_wm` buffer and multiplicative match/nonmatch comparator). Reducing `g_wm_pA` from `45.0` to `25.0 pA` stabilizes the 1.8 s delay operating point (`max_r_50: 0.9953 -> 0.7904`, `0/660` aborts) without compromising `m_wm` retention or `y`-axis behavioral choice. It does **not** establish spiking-only endogenous persistent delay activity (note `delay_pfc_m_sel_d100 = -0.4405 Hz`), biophysical uniqueness, or biological validation. Note also that `Mid R7 v1` (`PARTIAL_NEGATIVE`, `6aa5c9b9`) remains preserved immutably.

## 4. Visualizations

- `V0`: [`figures/mid_r7_v2_v0_schematic.png`](figures/mid_r7_v2_v0_schematic.png)
- `V1`: [`figures/mid_r7_v2_v1_spont_raster.png`](figures/mid_r7_v2_v1_spont_raster.png)
- `V2`: [`figures/mid_r7_v2_v2_closed_loop.png`](figures/mid_r7_v2_v2_closed_loop.png)
- `V3`: [`figures/mid_r7_v2_v3_atlas.png`](figures/mid_r7_v2_v3_atlas.png) *(restores `v1`'s `NaN` `D=1.8s` bar above `m_lock=0.70`; `NoStim = 0.0`; `passed=True`)*

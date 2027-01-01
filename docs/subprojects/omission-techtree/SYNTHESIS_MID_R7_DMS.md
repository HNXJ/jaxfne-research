# Synthesis: Tier 2 `Mid` — Rung 7 (`fixation dms`, EGM-WM Dwell-Schmitt `v1`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`5/6` gates PASS: `MR7-G2..MR7-G6` ALL `True`; `MR7-G1` `False` solely on `1` single gaze abort in `CC_D180` out of `660` `dt=0.1 ms` trials; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `245ec5f8` (`origin/dev`, critic `76a5d668` `ACCEPT 98/100`)  
**Parent baseline:** `Mid R6 v1` `QUALIFIED` (`7b1b747d`, `6/6` PASS, critic `ACCEPT 94/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r7_dms_v1.json`](../../../works/fixation-oglo/data/techtree_mid_r7_dms_v1.json) (`elapsed_s = 1325.62 s`, `jaxfne==0.5.19`)  
**Seeds:** `MID_R7_DEV_SEEDS_20 = [15261..15280]` (`dt=0.05 ms` on `[15261..15266]`; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR7-G1..MR7-G6`, Exact Frozen `Lite R7 v3` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `MR7-G1_closure_determinism_firewall` | **`FAIL`** | `659/660` completed, **`1` abort in `CC_D180`** (`max_r_50 = 0.9953`, `NaN` abort placeholders in `CC_D180` means & `delta_px_nm_minus_m_y_d180`, `y_d180_acc = 0.975` counts abort as a miss); `all_finite = True` (per-step state arrays `sp`, `V_mV`, `m_wm`, `dm`, `dn`), `max_rate = 21.84 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `MR7-G2_nostim_silence_no_premature_comp` | `PASS` | `nostim_max_m_wm = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `MR7-G3_delay_retention_distractor_immunity` | `PASS` | `delay_m_wm_sel_d100 = +0.8752` (`20/20`, `p_sf = 0.000002`); `delay_m_wm_sel_dist = +0.8192` (`20/20`, `p_sf = 0.000002`); `dist_max_m_wm_other = 0.0` |
| `MR7-G4_neural_match_nonmatch_comparison` | `PASS` | `comp_match_d100 = +0.6351` (`20/20`, `p_sf = 0.000002`); `comp_nonmatch_d100 = +0.6980` (`20/20`, `p_sf = 0.000002`); `pfc_s_choice_nm_minus_m_d100 = +1.3333` (`18/20`, `p_sf = 0.000132`) |
| `MR7-G5_unconfounded_behavior_and_ablations` | `PASS` | `y_ortho_acc = 1.000`, `delta_px_nm_minus_m_y_d100 = +0.0649` (`20/20`, `p_sf = 0.000002`), `ablation_y_nowm = +0.0630` (`20/20`, `p_sf = 0.000002`), `ablation_y_nocomp = +0.0651` (`20/20`, `p_sf = 0.000002`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0` |
| `MR7-G6_dt005_robustness` | `PASS` | `30/30` completed (`[15261..15266]`), `0` aborts, `max_rate = 24.15 Hz`, `nostim_max_m_wm = 0.0`, `d100_delay_m_wm_sel = +0.8761` |

## 2. Accuracy & Secondary Diagnostics (Reported Verbatim)

- **Accuracy:** `y_ortho_acc = 1.000`, `y_alpha0_acc = 1.000`, `y_d060_acc = 0.975`, `y_d180_acc = 0.975`, `y_dist_acc = 0.950`, `d100_all_pairs = 0.750`, `y_nowm_acc = 0.575`, `y_nocomp_acc = 0.475`.
- **Behavioral contrasts:** `delta_px_nm_minus_m_d100 = +0.0418` (`20/20`, `p_sf = 0.000002`), `y_d060 = +0.0635` (`20/20`, `p_sf = 0.000002`), `y_dist = +0.0647` (`19/20`, `p_sf = 0.000004`), `y_nowm = +0.0020` (`p_sf = 0.142309`), `y_nocomp = -0.0002` (`p_sf = 0.905359`), `y_alpha0 = +0.0737` (`20/20`, `p_sf = 0.000002`).
- **Retention checks:** `delay_m_wm_sel_y_nocomp = +0.8754` (`20/20`, `p_sf = 0.000002`).
- **Near-boundary radii:** `CC_D180` (`1` abort, `max_r_50 = 0.9953`), `BB_D100` (`0` aborts, `max_r_50 = 0.9620`), `CC_D100` (`max_r_50 = 0.8825`), `CD_D180` (`max_r_50 = 0.8505`).
- **Null spiking-delay finding:** `delay_pfc_m_sel_d100 = +0.0655 Hz` (`11/20`, `p_sf = 0.721958`) — persistent spiking selectivity in `PFC(M)` during the delay is not detected under `g_wm_pA = 45.0 pA`, even though the `m_wm` state buffer holds `+0.8752` selectivity.

## 3. Mechanistic Scope & Boundary

This rung tests the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 225`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle `m_wm` buffer and multiplicative match/nonmatch comparator). It establishes within-model sufficiency and ablation necessity of `m_wm` and the comparator for behavioral choice — **not** spiking-only endogenous persistent delay activity (note the null `delay_pfc_m_sel_d100`), biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/mid_r7_v0_schematic.png`](figures/mid_r7_v0_schematic.png)
- `V1`: [`figures/mid_r7_v1_spont_raster.png`](figures/mid_r7_v1_spont_raster.png)
- `V2`: [`figures/mid_r7_v2_closed_loop.png`](figures/mid_r7_v2_closed_loop.png)
- `V3`: [`figures/mid_r7_v3_atlas.png`](figures/mid_r7_v3_atlas.png) *(shows blank `D=1.8s` bar due to `CC_D180` `NaN` from the single abort)*

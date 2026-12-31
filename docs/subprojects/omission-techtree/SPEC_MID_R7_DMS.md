# Pre-Execution Specification: Tier 2 `Mid` — Rung 7 (`fixation dms`, EGM-WM Dwell-Schmitt `v1`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R6 v1` `QUALIFIED` (`origin/dev@7b1b747d`, `6/6` PASS, `0/330` ab, critic `ACCEPT 94/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds **`MID_R7_DEV_SEEDS_20 = [15261..15280]`** (`dt=0.05 ms` on `[15261..15266]`; strictly disjoint from `Mid R1–R6` `[15101..15260]`, diagnostic `{15135, 15136, 15191, 15192}`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r7_dms_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r7_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Frozen Zero-Shot Transfer from `Lite R7 v3` (`DMS_V3_PARAMS`)

- **Model parameters:** **100% identical to frozen `DMS_V3_PARAMS`** (`onset_mode="schmitt"`, `y_hi=0.40`, `y_lo=0.10`, `dwell_steps=2`, `ref_steps=10`, `onset_lag_steps=12`, `tau_wm_s=6.0`, `m_lock=0.70`, `g_wm_pA=45.0`, `g_choice_pA=160.0`, `g_om_pA=0.0`).
- **Pre-exec 2-seed pilot (`[15135, 15136]`, `93.18 s` at 2 CPUs):** `22/22` completed, `0` aborts, `max_r_50=0.7159`, `max_rate=20.19 Hz`, `NoStim=0.0`, `sample_d=0.0`, `delay_m_wm_sel=0.8759` (`dist=0.8187`, `other=0.0`), `comp_match=0.6959`, `comp_nonmatch=0.6996`, `dpx_nm−m=+0.0732` (`NoWM=-0.0027`, `NoComp=+0.0020`).
- **Qualification cohort:** `33` conditions (`DMS_QUAL_CONDITIONS`) × `20` seeds (`660` `dt=0.1 ms` trials) + `5` conditions × `6` seeds (`30` `dt=0.05 ms` trials) = **`690` trials**.

## 2. Qualification Gates (`MR7-G1..MR7-G6`, Exact `Lite R7` Thresholds)

Identical to `lite_r7_dms.py:949-1000` (`MR7-G1` closure/determinism/firewall + `eph_cross_area_edges == 0`, `MR7-G2` `NoStim` & premature comparator silence `< 0.05`, `MR7-G3` delay retention & distractor immunity `> 0.70` / `other < 0.05`, `MR7-G4` neural match/nonmatch comparison `> 0.40` & `PFC(S)` choice, `MR7-G5` unconfounded orthogonal y-axis behavior `> 0.75` + `NoWM`/`NoComp` ablations, `MR7-G6` `dt=0.05` `30/30` `0` aborts & `d100_sel > 0.70`). Zero threshold relaxation.

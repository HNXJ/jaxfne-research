# Pre-Execution Specification: Tier 2 `Mid` — Rung 8 (`fixation gdms`, EGM-GWM `v1`, `g_wm_pA = 25.0 pA`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Mid R7 v2` `QUALIFIED` (`172232ee`, `6/6` PASS, `0/660` aborts, `max_r_50 = 0.7904`, critic `ACCEPT 98/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`). *Pinned-venv continuity exception:* `pyproject.toml:18` requires `jaxfne>=0.5.20` for new tiers; Tier 2 `Mid` intentionally stays pinned to `jaxfne==0.5.19` (`~/.venvs/jomission0519gpu`) for uniform within-tier engine continuity across `Mid R1–R8` (consistent with the version-conditioning policy in `results/jaxfne_0520_migration.json`). Tier 3 `Large` adopts `jaxfne==0.5.20`.  
**Seed firewall:** Fresh disjoint dev seeds **`MID_R8_DEV_SEEDS_20 = [15281..15300]`** (`dt=0.05 ms` on `[15281..15286]`; strictly disjoint from `Mid R1–R7 v2` `[15101..15280]`, `[15301..15320]`, diagnostic `{15135, 15136, 15191, 15192}`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r8_gdms_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r8_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Parameters — Single-Delta Inheritance from `Mid R7 v2` (`g_wm_pA = 25.0 pA`)

- Because `GDMS_QUAL_CONDITIONS` includes `CC_D180` (`lite_r8_gdms.py:335`), `MID_R8_PARAMS` inherits the qualified **`g_wm_pA = 25.0 pA`** from `Mid R7 v2` (`172232ee`, which dropped `CC_D180` `max_r_50` from `0.9953` abort to `0.7904` across `20` seeds).
- **Single delta vs. `GDMSParams()`:** `g_wm_pA: 45.0 -> 25.0 pA`. Every other field is 100% identical to frozen `GDMSParams()` (`g_choice_pA=160.0`, `tau_r_ctx_s=0.08`, `bg_margin=0.20`, `y_hi=0.40`, `y_lo=0.10`, `dwell_steps=2`, `ref_steps=10`, `onset_lag_steps=12`, `tau_wm_s=6.0`, `m_lock=0.70`, `g_om_pA=0.0`).
- **Pre-exec 2-seed pilot (`g_wm_pA = 25.0 pA`, `[15135, 15136]`, `106.01 s` at 2 CPUs, 16 conditions × 2 seeds):** `32/32` completed, `0` aborts, `max_r_50 = 0.5978` (down from `0.7159` at `g_wm_pA = 45.0 pA`), `cc180_max_r50 = 0.3951`, `max_rate_hz = 20.0 Hz`, `nostim_max_m = 0.0`, `cos_ret_y = 1.0000`, `cos_ret_ac_ac = 0.9788`, `cos_ret_dist = 1.0000`, `dist_other = 0.0`, `psych_d_diff = [-0.6955, -0.2473, +0.1166, +0.6072, +0.6978]` (`ρ = 1.000`), `psych_dpx = [0.0000, +0.0166, +0.0487, +0.0603, +0.0615]` (`ρ = 1.000`), `ac_bd_minus_ac_ac = +1.2914`, `dpx_nm_m_y = +0.0615`, `dpx_nowm = -0.0027`, `dpx_nocomp = +0.0055`. *(Prior `g_wm_pA = 45.0` pilot: `28/28`, `0` aborts, `max_r_50 = 0.7159`, `ac_bd_minus_ac_ac = +1.2342`.)*

## 2. Qualification Gates (`MR8-G1..MR8-G6`, Exact `Lite R8` Thresholds)

Identical to `lite_r8_gdms.py:894-948` (`mid_r8_gdms.py:357+`, plus `eph_cross_area_edges == 0`). Zero threshold relaxation.

## 3. Mechanistic Scope & Boundary

This rung evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-GWM` architecture (`N = 225`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle continuous-vector `m_wm` buffer and cosine-similarity comparator). It tests within-model sufficiency and ablation necessity for graded match/nonmatch behavior — **not** spiking-only persistent delay activity, biophysical uniqueness, or biological validation.

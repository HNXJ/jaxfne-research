# Pre-Execution Specification: Tier 2 `Mid` — Rung 6 (`fixation fourglo`, EGM `v1`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R5 v2` `QUALIFIED` (`origin/dev@6efdbf01`, `6/6` PASS, `10/10` keys, critic `ACCEPT 99/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds **`MID_R6_DEV_SEEDS_20 = [15241..15260]`** (`dt=0.05 ms` on `[15241..15246]`; strictly disjoint from `Mid R1–R5` `[15101..15230]`, diagnostic `{15135, 15136, 15191, 15192}`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r6_fourglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r6_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Frozen Zero-Shot Transfer from `Lite R6 v4` (EGM)

- **Model parameters:** **100% identical to frozen `EGMParams()`** (`V1(M)` afferent, `tau_r_ctx_s=0.08`, `evt_thr=0.32`, `ref_steps=10`, `onset_lag_steps=12`, `tau_seq_s=0.50`, `tau_hold_s=4.0`, `tau_gap_s=0.08`, `k_sw=2.0`, `th_rep=2.20`, `eta_T=2.5`, `tau_T_s=25.0`, `x_static_nostd=0.65`, `g_ctx_pA=240.0`, `g_fb=0.0`, `g_om_pA=0.0`).
- **Pre-exec 2-seed pilot (`[15135, 15136]`, `215.82 s` at 2 CPUs):** `22/22` completed, `0` aborts, `max_r_50=0.9822`, `max_rate=14.62 Hz`, `expch_lo_v1_ch=+5.903 Hz` (`sstd_abl=+5.903 Hz`), `pure_ssa_v1_ch=+1.042 Hz`, `t_sel=+0.6462`, `t_vs_nostim=+0.6648`, `NoStim yh_max=0.0 / e_sum=0.0`, `rep_go_pfc=+4.601 Hz` (`ctx_abl=+5.382 Hz`), `nov_go_pfc=+10.330 Hz` (`ctx_abl=+9.809 Hz`).
- **Qualification cohort:** `15` conditions × `20` seeds (`300` `dt=0.1 ms` trials) + `5` conditions × `6` seeds (`30` `dt=0.05 ms` trials) = **`330` trials**.

## 2. Qualification Gates (`MR6-G1..MR6-G6`, Exact `Lite R6 v4` Thresholds)

Identical to [`SPEC_LITE_R6_FOURGLO.md`](SPEC_LITE_R6_FOURGLO.md) §3 (`MR6-G1` closure/determinism/firewall incl. `eph_cross_area_edges == 0`, `MR6-G2` `expch_lo_v1_ch > 0` & `sSTD` ablation, `MR6-G3` `T` selectivity & `NoStim < 0.05`, `MR6-G4` `Rep GO` & `Nov GO` + `NoCtx` ablations, `MR6-G5` `dt=0.05` `30/30` `0` aborts, `MR6-G6` ephaptic audit & `V0–V3` figures). Zero threshold relaxation.

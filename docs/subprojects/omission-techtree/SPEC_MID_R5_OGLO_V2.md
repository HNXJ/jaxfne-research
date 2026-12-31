# Pre-Execution Specification: Tier 2 `Mid` — Rung 5 (`fixation oglo`, `v2` — `n = 20` Power Upgrade)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R5 v1` `PARTIAL_NEGATIVE` (`origin/dev@450294d0`, `7/10` keys `True`, `12/14` contrasts `p_sf < 0.05`, `0/135` aborts, critic `6bd54873` `ACCEPT 97/100`; preserved immutably without threshold relaxation)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds **`MID_R5_V2_DEV_SEEDS_20 = [15211..15230]`** (`dt=0.05 ms` on `[15211..15216]`, strictly disjoint from `Mid R1–R4` `[15101..15180]`, `Mid R5 v1` `[15201..15210]`, diagnostic `{15135, 15136, 15191, 15192}`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r5_oglo_v2.json` (`v1` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r5_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Change (Sample-Size Upgrade ONLY; Zero Parameter Drift; Zero Gate Relaxation)

- **Model parameters:** **100% identical to frozen `LiteR5Params()` (`v9`/`v8` physics)** and `Mid R5 v1` (`g_om_pA=600.0`, `veto_gain=4.0`, `e_om_thr=0.05`, `w_conc_thr=0.05`, `w_conc_width=0.05`).
- **Sample size (matching `Lite R5 v9`):** `n = 10 → n = 20` (`240` `dt=0.1 ms` trials + `n_dt005_seeds = 6` = `30` `dt=0.05 ms` trials = `270` total trials).
- **Qualification gates (`MR5-G1..MR5-G6`):** Identical to [`SPEC_MID_R5_OGLO.md`](SPEC_MID_R5_OGLO.md) §2 (`MR5-G3`: `>= 18/20` complete = `90%`; `MR5-G4c`: `>= 16/20` positive = `80%`; exact `2^20` two-sided paired sign-flip `p_sf`). Zero threshold relaxation.

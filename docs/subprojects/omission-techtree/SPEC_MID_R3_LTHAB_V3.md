# Pre-Execution Specification: Tier 2 `Mid` — Rung 3 (`fixation longterm habituation`, `v3`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R3 v2` `PARTIAL_NEGATIVE` (`origin/dev@fb20a6d7`, `7/9` keys PASS; `Mid R3 v1` `4d70c572`, `5/6` PASS; both preserved immutably without threshold relaxation)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds `MID_R3_V3_DEV_SEEDS_10 = [15171..15180]` (strictly disjoint from `Mid R1` `[15101..15110]`, `Mid R2 v1` `[15111..15120]`, `Mid R2 v2` `[15121..15126, 15137..15140]`, `Mid R3 v1` `[15141..15150]`, `Mid R3 v2` `[15161..15170]`, `Mid R4` reserved `[15151..15160]`, diagnostic `[15135, 15136, 15191, 15192]`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r3_lthab_v3.json` (`v1` & `v2` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r3_v3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1` & `v2` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Exact Frozen `LiteR3Params()` + Causal Arrival-Aligned `120 ms` Readout

- **Model parameters:** **100% identical to frozen `LiteR3Params()`** (`u_dep = 1.20 /(Hz·s)`, `tau_fast = 0.10 s`, `tau_rec = 4.5 s`, `r_set = 14.0 Hz`, `x_min = 0.45`, `100 ms` `+180 pA` flash, `evoked_window_steps = 6` = `120 ms`).
- **Causal arrival-aligned readout window (derived prospectively from `Mid R2 v2` measured `t_20 = {12.1, 21.0, 30.4, 40.2, 50.0} ms`):**
  - `MID_R3_AREA_LAG_STEPS = {"V1": 0, "V4": 0, "TEO": 1, "FEF": 1, "PFC": 2}` (`0, 0, 20, 20, 40 ms`, i.e., `round((t_20 - t_20(V1)) / 20 ms)`: `0.000 → 0, 0.445 → 0, 0.915 → 1, 1.405 → 1, 1.895 → 2`).
  - Pre-`F1` leakage window stays strictly `[-100, 0) ms` before `F1` onset (`lag = 0`).
- **Pre-exec 4-seed diagnostic (`[15135, 15136, 15191, 15192]`, `141.7 s`):** `4/4` completed, `0` aborts, `err_hab = 0.2739`, `V1..PFC`: `F1 = [17.36, 16.38, 16.15, 15.62, 15.97]`, `H_drop = [3.39, 3.88, 3.82, 3.65, 3.88]`, `Hab−C0 = [3.62, 3.21, 2.92, 3.07, 3.10]`, `Rec = [3.04, 2.89, 3.65, 2.84, 3.70] Hz`.

## 2. Qualification Gates (`MR3-G1..MR3-G6`, Unchanged from `v1`/`v2`)

Identical to [`SPEC_MID_R3_LTHAB.md`](SPEC_MID_R3_LTHAB.md) §2. Zero edits to `v1`/`v2` receipts or figures.

# Pre-Execution Specification: Tier 2 `Mid` — Rung 3 (`fixation longterm habituation`, `v2`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R3 v1` `PARTIAL_NEGATIVE` (`origin/dev@4d70c572`, `5/6` PASS, preserved immutably without threshold relaxation; `MR3-G4a/b/c` failed on `n = 10` consistency/power despite all means clearing thresholds)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds `MID_R3_V2_DEV_SEEDS_10 = [15161..15170]` (strictly disjoint from `Mid R1` `[15101..15110]`, `Mid R2 v1` `[15111..15120]`, `Mid R2 v2` `[15121..15126, 15137..15140]`, `Mid R3 v1` `[15141..15150]`, `Mid R4` reserved `[15151..15160]`, diagnostic `[15135, 15136, 15191, 15192]`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r3_lthab_v2.json` (`v1` receipt untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r3_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1` figures untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Parameter Delta

- **Delta (`v1` → `v2`):** **`u_dep: 1.20 → 2.40 /(Hz·s)`** (`MID_R3_V2_PARAMS = LiteR3Params(evoked_window_steps=8, u_dep=2.40)`).
- **Everything else frozen identically:** `Mid R1` circuit, `LiteR1Params`, `100 ms` flash (`+180 pA`), `evoked_window_steps = 8` (`[0, 160) ms`), `tau_fast = 0.10 s`, `tau_rec = 4.5 s`, `r_set = 14.0 Hz`, `x_min = 0.45`, `50%` non-depressing fraction, and **all `MR3-G1..MR3-G6` gate thresholds 100% unchanged**.
- **Pre-exec 4-seed diagnostic (`[15135, 15136, 15191, 15192]`, `147.41 s`):** `4/4` completed, `0` aborts, `err_hab = 0.2668`, `stationarity ∈ [-0.051, +0.042] Hz`, `V1..PFC`: `F1 = [12.46, 12.20, 12.11, 12.50, 12.11]`, `H_drop = [4.43, 5.06, 4.80, 4.88, 4.69]` (`4/4` pos all 5 areas), `Hab−C0 = [4.06, 3.73, 3.95, 4.56, 4.88]`, `Rec = [3.82, 3.84, 3.75, 3.97, 4.21] Hz` (`4/4` pos all 5 areas).

## 2. Qualification Gates (`MR3-G1..MR3-G6`, Unchanged from `v1`)

Identical to [`SPEC_MID_R3_LTHAB.md`](SPEC_MID_R3_LTHAB.md) §2. Zero edits to `v1` receipts, figures, or any `Lite`/`Mid R1–R2` files.

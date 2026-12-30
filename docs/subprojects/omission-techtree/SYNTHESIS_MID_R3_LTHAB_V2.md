# Synthesis: Tier 2 `Mid` — Rung 3 (`fixation longterm habituation`, `v2` — `PARTIAL_NEGATIVE`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `PARTIAL_NEGATIVE` (`7/9` gate keys `True`; `MR3-G1, G2, G3, G4b, G4c, G5, G6` `PASS`, `MR3-G4a` `FAIL`; preserved immutably without threshold relaxation)  
**Pre-exec freeze commit:** `origin/dev@acf85052` (critic `9d765730`, `VERDICT: ACCEPT 96/100`)  
**Parent baseline:** `Mid R3 v1` `PARTIAL_NEGATIVE` (`origin/dev@4d70c572`, `5/6` PASS)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu`, `dt_ms = 0.1`  
**Receipt:** `works/fixation-oglo/data/techtree_mid_r3_lthab_v2.json` (immutable)  
**Seeds:** `MID_R3_V2_DEV_SEEDS_10 = [15161..15170]`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `0` cross-area ephaptic edges.

## 1. Headline Result

Doubling `u_dep: 1.20 → 2.40 /(Hz·s)` with `evoked_window_steps = 8` (`[0, 160) ms`) passed **`MR3-G1`, `MR3-G2`, `MR3-G3`, `MR3-G4b` (falsifier `Hab−C0 = +2.44..+3.33 Hz`, `p_sf ≤ 0.0215` all 5 areas), `MR3-G4c` (recovery `Rec = +2.14..+2.65 Hz`, `p_sf ≤ 0.0176` all 5 areas), `MR3-G5`, and `MR3-G6`**. It **failed `MR3-G4a`**: all 5 areas passed `F1 > 5.0` and `p_sf < 0.05`, but `V4/TEO` had `n_pos = 7/10` and `PFC` had `n_pos = 8/10` and `H_drop = 1.63 Hz (< 2.0 Hz)`.

## 2. Per-Area Summary (`n = 10`, `u_dep = 2.40`, `160 ms` Window)

| Area | `F1` (Hz) | `F56` (Hz) | `H_drop` (Hz) | `n_pos` / `p_sf` | `Hab−C0` (`p_sf`) | `Rec` (`n_pos` / `p_sf`) |
|---|---:|---:|---:|---|---|---|
| `V1` | `11.25` | `8.98` | `2.27` | `9/10` / `0.0156` | `+2.44` (`0.0156`) | `+2.14` (`9/10` / `0.0059`) |
| `V4` | `10.90` | `8.31` | `2.60` | **`7/10`** / `0.0234` | `+2.86` (`0.0176`) | `+2.46` (`8/10` / `0.0078`) |
| `TEO` | `10.94` | `8.57` | `2.37` | **`7/10`** / `0.0313` | `+3.27` (`0.0137`) | `+2.65` (`9/10` / `0.0059`) |
| `FEF` | `11.04` | `8.96` | `2.08` | `9/10` / `0.0254` | `+3.33` (`0.0078`) | `+2.34` (`9/10` / `0.0176`) |
| `PFC` | `10.64` | `9.01` | **`1.63`** | **`8/10`** / `0.0488` | `+2.81` (`0.0215`) | `+2.41` (`9/10` / `0.0176`) |

## 3. Diagnosis & Disposition

1. **`r_set_hz = 14.0 Hz` self-limiting equilibrium:** Raising `u_dep` to `2.40` depressed `x_syn(F1)` during startup/spontaneous bursts (dropping `PFC F1` from `11.93` in `v1` to `10.64 Hz` in `v2`) while `x_syn(F5/F6)` stayed near `~0.60`.
2. **`160 ms` window dilution:** Stretching the readout window from `120 ms` to `160 ms` diluted every area's evoked amplitude by `0.75×` while mixing in pre-arrival baseline noise (`TEO/FEF/PFC`) or post-flash adaptation trough (`V1/V4`).
3. **Disposition:** Preserve `Mid R3 v2` immutably as `PARTIAL_NEGATIVE` (`7/9` keys PASS). Open **`Mid R3 v3`** using **exact frozen `LiteR3Params()` (`u_dep = 1.20`, `evoked_window_steps = 6` = `120 ms`)** with a **causal arrival-aligned `120 ms` readout window** derived prospectively from `Mid R2 v2`'s measured `t_20 = {12.1, 21.0, 30.4, 40.2, 50.0} ms`: `MID_R3_AREA_LAG_STEPS = {"V1": 0, "V4": 0, "TEO": 1, "FEF": 1, "PFC": 2}` (`0, 0, 20, 20, 40 ms`), on fresh disjoint seeds `[15171..15180]`.

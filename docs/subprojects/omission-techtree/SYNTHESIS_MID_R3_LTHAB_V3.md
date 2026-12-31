# Synthesis: Tier 2 `Mid` — Rung 3 (`fixation longterm habituation`, `v3` — `QUALIFIED`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `QUALIFIED` (`6/6` noncompensatory gates `PASS`, all `9/9` gate keys `True`; post-exec critic `b17a67fd`, `VERDICT: ACCEPT 99/100`)  
**Pre-exec freeze commit:** `origin/dev@d56e6e30` (critic `224cecc8` P1 wording fix `floor → round` applied before freeze)  
**Parent baselines:** `Mid R3 v2` `PARTIAL_NEGATIVE` (`fb20a6d7`, `7/9` keys PASS) and `Mid R3 v1` `PARTIAL_NEGATIVE` (`4d70c572`, `5/6` PASS) — both preserved immutably without threshold relaxation  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu`, `dt_ms = 0.1`  
**Receipt:** `works/fixation-oglo/data/techtree_mid_r3_lthab_v3.json`  
**Seeds:** `MID_R3_V3_DEV_SEEDS_10 = [15171..15180]` (strictly disjoint from all prior, reserved, diagnostic, and locked seed sets)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `0` cross-area ephaptic edges (`3910` within-column pairs).

## 1. Headline Result

With **exact frozen `LiteR3Params()`** (`u_dep = 1.20 /(Hz·s)`, `evoked_window_steps = 6` = `120 ms`, `100 ms` `+180 pA` flash, `x_min = 0.45`) and the **prospective causal arrival-aligned readout window** (`MID_R3_AREA_LAG_STEPS = {"V1": 0, "V4": 0, "TEO": 1, "FEF": 1, "PFC": 2}` = `round((t_20 - t_20(V1)) / 20 ms)` from `Mid R2 v2`), the 5-area `Mid` `AdexEph TFNE + sSTD` hierarchy (`V1 → V4 → TEO → FEF → PFC`, `N = 225`) passed **`6/6` noncompensatory gates (`9/9` gate keys `True`)**:

- **`10/10` unbroken `16.0 s` fixation** (`err_hab = 0.2628`, `0` aborts, `max_rate = 12.38 Hz`, `max_rel_diff = 0.0`).
- **Strictly monotonic ascending habituation depth (`10/10` positive, `p_sf = 0.001953125` in ALL 5 areas):** `V1 3.09 → V4 3.52 → TEO 3.85 → FEF 4.31 → PFC 4.57 Hz`.
- **Strong slow-mechanism falsifier separation (`Hab−C0`):** `+3.72` to `+5.83 Hz` (`p_sf ≤ 0.0117` in all 5 areas).
- **Strong spontaneous recovery after `5.3 s` silence (`Rec`):** `+3.90` to `+4.83 Hz` (`p_sf ≤ 0.0059` in all 5 areas).

## 2. Gate Results (`MR3-G1..MR3-G6`)

| Gate | Status | Key Measured Evidence |
|---|---|---|
| `MR3-G1_frozen_parity_and_pref1_zero` | **PASS** | `alpha=0` & `w_scale=1.0` CPU parity (`seed=15171, n_steps=200`): `0.0 mV`, `0` spikes; `eph_cross_area_edges=0`; `all_psth_complete=True`; `total_aborts=0`; pre-`F1` `0.0 Hz` |
| `MR3-G2_admissibility_x_bounds_and_stationarity` | **PASS** | `all_finite=True`, `max_cell_rate=12.38 Hz`, `x_syn ∈ [0.45, 1.0]`, `NoFlash_Hab` E drift `∈ [-0.016, +0.031] Hz` |
| `MR3-G3_continuous_16s_fixation` | **PASS** | `10/10` completed; `err_hab = 0.2628 (< 0.50)` |
| `MR3-G4_habituation_falsifier_recovery` | **PASS** | Parent gate: `MR3-G4a && MR3-G4b && MR3-G4c == True` |
| `MR3-G4a_habituation_depth` | **PASS** | `F1 = 15.88–17.08 Hz`, `H_drop = 3.09–4.57 Hz`, `10/10` positive, `p_sf = 0.001953125` in all 5 areas |
| `MR3-G4b_falsifier_separation` | **PASS** | `Hab−C0 = +3.72..+5.83 Hz`, `p_sf ∈ [0.001953, 0.0117]` in all 5 areas |
| `MR3-G4c_spontaneous_recovery` | **PASS** | `Rec = +3.90..+4.83 Hz`, `p_sf ∈ [0.001953, 0.0059]` in all 5 areas |
| `MR3-G5_ephaptic_dt_and_determinism` | **PASS** | `dt=0.05` (`[15171..15173]`): `H_drop = 2.08–4.75 Hz`, `Rec = 1.93–2.66 Hz` (all `> 0`); `max_rel_diff = 0.0` |
| `MR3-G6_visualizations_generated` | **PASS** | `mid_r3_v3_v{0..3}_*.png` generated and visually inspected |

## 3. Per-Area Habituation, Falsifier & Recovery Summary (`n = 10`)

| Area (lag) | `F1` (Hz) | `F56` (Hz) | `H_drop` (Hz, 95% CI) | `n_pos` / `p_sf` | `Hab−C0` (95% CI, `p_sf`) | `Rec` (95% CI, `n_pos` / `p_sf`) |
|---|---:|---:|---|---|---|---|
| `V1` (`0 ms`) | `17.08` | `13.99` | `3.09` `[1.96, 4.22]` | `10/10` / `0.00195` | `+3.72` `[1.31, 6.12]`, `0.0117` | `+3.90` `[2.26, 5.55]`, `9/10` / `0.0039` |
| `V4` (`0 ms`) | `16.53` | `13.01` | `3.52` `[2.25, 4.78]` | `10/10` / `0.00195` | `+3.95` `[2.07, 5.82]`, `0.0039` | `+4.49` `[2.16, 6.82]`, `9/10` / `0.0059` |
| `TEO` (`20 ms`) | `16.30` | `12.44` | `3.85` `[2.84, 4.87]` | `10/10` / `0.00195` | `+5.10` `[2.32, 7.88]`, `0.0078` | `+4.64` `[2.90, 6.38]`, `9/10` / `0.0039` |
| `FEF` (`20 ms`) | `15.90` | `11.60` | `4.31` `[2.75, 5.86]` | `10/10` / `0.00195` | `+4.68` `[2.49, 6.86]`, `0.00195` | `+4.44` `[2.34, 6.55]`, `9/10` / `0.0039` |
| `PFC` (`40 ms`) | `15.88` | `11.31` | `4.57` `[3.34, 5.80]` | `10/10` / `0.00195` | `+5.83` `[2.84, 8.83]`, `0.0078` | `+4.83` `[3.49, 6.16]`, `10/10` / `0.00195` |

- **Ephaptic coupling diagnostic (`MR3-G5`):** `alpha = 0.02 − 0.0` `H_drop` difference: `V1 +0.75 (p=0.512)`, `V4 +0.87 (p=0.504)`, `TEO +1.67 (p=0.213)`, `FEF +2.21 (p=0.066)`, `PFC +2.13 Hz (p=0.047)`.
- **Note on `recovery_fraction > 1.0` (`1.03–1.28`):** Reflects finite-sample variance of `F_rec` relative to `F56` across `n = 10` seeds.
- **Boundary:** Within-model computational qualification only; `v1` and `v2` `PARTIAL_NEGATIVE` receipts preserved immutably; zero empirical omission data accessed.

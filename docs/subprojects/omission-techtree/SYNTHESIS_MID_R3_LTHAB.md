# Synthesis: Tier 2 `Mid` — Rung 3 (`fixation longterm habituation`, `v1` — `PARTIAL_NEGATIVE`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `PARTIAL_NEGATIVE` (`5/6` noncompensatory gates `PASS`; `MR3-G4a/b/c` failed on `n = 10` seed-level consistency / exact sign-flip power across 5 simultaneous areas despite every mean effect-size threshold passing; preserved immutably without threshold relaxation)  
**Pre-exec freeze commit:** `origin/dev@636fccf7` (critic `e9c9658e`, `VERDICT: ACCEPT 98/100`)  
**Parent baseline:** `Mid R2 v2` `QUALIFIED` (`origin/dev@82d52c02`, `6/6` PASS, critic `d61a22d9` `ACCEPT 95/100`)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu`, `dt_ms = 0.1`  
**Receipt:** `works/fixation-oglo/data/techtree_mid_r3_lthab_v1.json` (immutable)  
**Seeds:** `MID_R3_DEV_SEEDS_10 = [15141..15150]` (disjoint from `Mid R1/R2`, diagnostic `[15135, 15136, 15191, 15192]`, and locked confirmatory `[15127..15134]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `0` cross-area ephaptic edges (`3910` within-column pairs).

## 1. Headline Result

With frozen `LiteR3Params(evoked_window_steps=8)` (`u_dep = 1.20`, `[0, 160) ms` readout window), the 5-area `Mid` `AdexEph TFNE + sSTD` circuit (`V1 → V4 → TEO → FEF → PFC`, `N = 225`) passed **`MR3-G1`, `MR3-G2`, `MR3-G3`, `MR3-G5`, and `MR3-G6`** (`10/10` unbroken `16.0 s` fixation, `err = 0.2396`, `0` aborts, `stationarity ∈ [-0.072, -0.043] Hz`, `max_rel_diff = 0.0`) and **cleared every mean effect-size threshold across all 5 areas** (`F1 = 10.94–11.93`, `H_drop = 2.18–2.89`, `Hab−C0 = 2.53–2.88`, `Rec = 2.28–2.99 Hz`). However, **`MR3-G4a/b/c` failed** on `n = 10` seed-level consistency and exact sign-flip power.

## 2. Gate Results (`MR3-G1..MR3-G6`)

| Gate | Status | Key Measured Evidence |
|---|---|---|
| `MR3-G1_frozen_parity_and_pref1_zero` | **PASS** | `alpha=0` & `w_scale=1.0` CPU parity (`seed=15141, n_steps=200`): `0.0 mV`, `0` spikes; `eph_cross_area_edges=0`; `all_psth_complete=True`; `total_aborts=0`; pre-`F1` `0.0 Hz` |
| `MR3-G2_admissibility_x_bounds_and_stationarity` | **PASS** | `all_finite=True`, `max_cell_rate=12.28 Hz`, E `4.23–4.91 Hz`, PV `7.79–9.26 Hz`, `x_syn ∈ [0.45, 1.0]`, `NoFlash_Hab` E drift `∈ [-0.072, -0.043] Hz` |
| `MR3-G3_continuous_16s_fixation` | **PASS** | `10/10` completed; `err_hab = 0.2396 (< 0.50)`; `Δ(Hab−NoFlash) = +0.0592` (`p_sf = 0.00195`) |
| `MR3-G4a_habituation_depth` | **FAIL** | All 5 areas pass `F1 > 5.0`, `H_drop > 2.0`, `p_sf < 0.05`; `TEO` & `PFC` have `n_pos = 8/10` (`< 9/10`) |
| `MR3-G4b_falsifier_separation` | **FAIL** | All 5 areas pass mean `Hab−C0 > 1.5 Hz`; `V4` (`p=0.0586`) & `TEO` (`p=0.0605`) miss `p_sf < 0.05` |
| `MR3-G4c_spontaneous_recovery` | **FAIL** | All 5 areas pass mean `Rec > 1.0 Hz`; `FEF` (`p=0.0918`) & `PFC` (`p=0.0586`) miss `p_sf < 0.05` |
| `MR3-G5_ephaptic_dt_and_determinism` | **PASS** | `dt=0.05` (`[15141..15143]`): `H_drop = 1.97–4.02 Hz`, `Rec = 2.23–5.58 Hz` (all `> 0`); `max_rel_diff = 0.0` |
| `MR3-G6_visualizations_generated` | **PASS** | `mid_r3_v{0..3}_*.png` generated and visually inspected |

## 3. Per-Area Habituation, Falsifier & Recovery Summary (`n = 10`)

| Area | `F1` (Hz) | `F56` (Hz) | `H_drop` (Hz, 95% CI) | `n_pos` / `p_sf` | `C0` `H_drop` | `Hab−C0` (`n_pos` / `p_sf`) | `Rec` (`n_pos` / `p_sf`) |
|---|---:|---:|---|---|---|---|---|
| `V1` | `11.60` | `9.42` | `2.18` `[0.86, 3.50]` | `9/10` / `0.0117` | `-0.39` | `+2.57` (`9/10` / `0.0352`) | `+2.63` (`9/10` / `0.0234`) |
| `V4` | `10.94` | `8.64` | `2.30` `[0.53, 4.07]` | `9/10` / `0.0195` | `-0.47` | `+2.77` (`8/10` / **`0.0586`**) | `+2.99` (`8/10` / `0.0234`) |
| `TEO` | `11.28` | `8.89` | `2.40` `[0.44, 4.35]` | **`8/10`** / `0.0234` | `-0.49` | `+2.88` (`8/10` / **`0.0605`**) | `+2.67` (`8/10` / `0.0488`) |
| `FEF` | `11.86` | `9.11` | `2.75` `[1.14, 4.37]` | `9/10` / `0.0059` | `+0.22` | `+2.53` (`6/10` / `0.0469`) | `+2.30` (`7/10` / **`0.0918`**) |
| `PFC` | `11.93` | `9.04` | `2.89` `[1.20, 4.58]` | **`8/10`** / `0.0078` | `+0.21` | `+2.68` (`7/10` / `0.0410`) | `+2.28` (`6/10` / **`0.0586`**) |

- **Ephaptic coupling diagnostic (`MR3-G5`):** `alpha = 0.02` vs `0.0` *strengthens* `H_drop` across all 5 areas (`V1 +1.39, p=0.0078; V4 +1.68, p=0.0430; TEO +1.94, p=0.0254; FEF +2.04, p=0.0391; PFC +2.37, p=0.0586 Hz`), while modestly increasing active error (`Δerr = +0.0898`, `p = 0.0039`).

## 4. Mechanistic Diagnosis & Disposition

In `mid_r3_v2_closed_loop.png` Panel B, `x_syn` at `F5/F6` only depletes to `~0.55–0.65` (well above `x_min = 0.45`), leaving `H_drop` at `2.18–2.89 Hz`. Preserve `Mid R3 v1` immutably as `PARTIAL_NEGATIVE` (`5/6` PASS) and test **`Mid R3 v2`** on fresh disjoint seeds `[15161..15170]` with the single-parameter delta **`u_dep: 1.20 → 2.40 /(Hz·s)`** (unchanged `x_min`, `evoked_window_steps=8`, and all `MR3-G1..MR3-G6` gate thresholds).

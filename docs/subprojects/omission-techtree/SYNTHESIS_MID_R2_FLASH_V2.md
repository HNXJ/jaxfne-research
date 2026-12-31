# Synthesis: Tier 2 `Mid` — Rung 2 (`fixation flash`, `v2` — `QUALIFIED`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `QUALIFIED` (`6/6` noncompensatory gates `PASS`, all 9 gate keys `True`; post-exec critic `d61a22d9`, `VERDICT: ACCEPT 95/100`)  
**Pre-exec freeze commit:** `origin/dev@ccf31749` (critic `2a14c71c`, `VERDICT: ACCEPT 99/100`)  
**Parent baseline:** `Mid R2 v1` `PARTIAL_NEGATIVE` (`origin/dev@fea8b7b6`, `5/6` PASS, preserved immutably; failed `MR2-G2` solely on `PFC tail_e_hz.mean = -5.0370 Hz`)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu`, `dt_ms = 0.1`  
**Receipt:** `works/fixation-oglo/data/techtree_mid_r2_flash_v2.json`  
**Seeds:** `MID_R2_V2_DEV_SEEDS_10 = [15121, 15122, 15123, 15124, 15125, 15126, 15137, 15138, 15139, 15140]` (disjoint from `Mid R1`, `Mid R2 v1`, pilot `[15135, 15136]`, and locked confirmatory `[15127..15134]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `0` cross-area ephaptic edges (`3910` within-column pairs).

## 1. Headline Result

With the single protocol delta **`flash_duration_steps: 5 → 3` (`100 ms → 60 ms`)** and **all `LiteR1Params`, flash amplitudes (`80 / 180 pA`), windows, and `MR2-G1..MR2-G6` gate thresholds 100% unchanged**, the frozen 5-area `Mid` `AdexEph TFNE` circuit (`V1 → V4 → TEO → FEF → PFC`, `N = 225`) passed **`6/6` noncompensatory gates** (`9/9` gate keys `True`): `10/10` fixation completion (`err_hf = 0.4933`), lossless evoked propagation (`13.22–14.14 Hz`), strict contrast monotonicity in all 5 areas, razor-sharp ascending `t_20` latencies across all 4 hops (`+8.9` to `+9.8 ms/hop`, Bonferroni `p_bonf = 0.0078125`), full recovery inside `[+200, +500) ms` (`PFC tail = -3.33 Hz`, `1.67 Hz` margin), and exact repeat determinism (`max_rel_diff = 0.0`).

## 2. Gate Results (`MR2-G1..MR2-G6`)

| Gate | Status | Key Measured Evidence |
|---|---|---|
| `MR2-G1_frozen_parity_and_preflash_zero` | **PASS** | `seed=15121, n_steps=200, backend=cpu`: all 4 parity diffs `0.0`, `spike_diff_count=0`, `eph_cross_area_edges=0`; `50/50` `psth_complete=True`; `preflash_max_abs_hz=0.0` (HF & LF) |
| `MR2-G2_physiological_admissibility_and_recovery` | **PASS** | `all_finite=True`, `max_cell_rate=14.34 Hz (< 80)`, all 5 areas E/PV inside `[1, 25]` / `[2, 50]` Hz; `tail_e_hz.mean` in `[-3.41, -2.26] Hz` (all `|mean| < 5.0 Hz`) |
| `MR2-G3_fixation_preservation` | **PASS** | `10/10` completed; `err_hf = 0.4933` (`< 0.55`); paired `Δ(HF−NF) = +0.0239` (CI `[+0.0022, +0.0456]`, `p_sf = 0.0332`) |
| `MR2-G4_propagation_latency_monotonicity` | **PASS** | Parent gate: `MR2-G4a && MR2-G4b && MR2-G4c == True` |
| `MR2-G4a_evoked_propagation` | **PASS** | `HighFlash` evoked E `13.22–14.14 Hz` (`>> 2.0`), `10/10` positive (`p_sf = 0.001953125`) in all 5 areas |
| `MR2-G4b_ascending_latency` | **PASS** | `t_20 = {V1: 12.1, V4: 21.0, TEO: 30.4, FEF: 40.2, PFC: 50.0} ms`; all 4 hops `10/10` positive, `p_sf = 0.001953125`, `p_bonf = 0.0078125` |
| `MR2-G4c_contrast_monotonicity` | **PASS** | `0 < LowFlash < HighFlash` in all 5 areas (`LowFlash`: `5.67–6.25 Hz`) |
| `MR2-G5_ephaptic_dt_and_determinism` | **PASS** | `dt=0.05` (`seed=15121`): `completed=True`, `all_finite=True`, `max_rate=13.19 Hz`, all 5 evoked `> 0` (`12.50–14.12 Hz`); `max_rel_diff = 0.0` |
| `MR2-G6_visualizations_generated` | **PASS** | `mid_r2_v2_v{0..3}_*.png` generated and visually inspected |

## 3. Evoked, Tail, and Ascending Latency Summary (`HighFlash`, `n = 10`)

| Area | `evoked_e_hz` (Hz) | `LowFlash` (Hz) | `tail_e_hz` (Hz, 95% CI) | `t_20` (ms, 95% CI) |
|---|---:|---:|---|---|
| `V1` | `13.36` | `5.72` | `-2.26` `[-3.25, -1.27]` | `12.1` `[9.70, 14.50]` |
| `V4` | `13.22` | `5.67` | `-3.03` `[-3.89, -2.17]` | `21.0` `[19.00, 23.00]` |
| `TEO` | `13.54` | `6.04` | `-3.27` `[-3.97, -2.57]` | `30.4` `[28.32, 32.48]` |
| `FEF` | `13.82` | `6.25` | `-3.41` `[-4.08, -2.74]` | `40.2` `[37.75, 42.65]` |
| `PFC` | `14.14` | `6.25` | `-3.33` `[-3.92, -2.75]` | `50.0` `[47.41, 52.59]` |

- **Paired adjacent-hop latency differences (`n = 10`, all `10/10` positive):** `V4-V1 = +8.9 ms` (`[8.04, 9.76]`), `TEO-V4 = +9.4 ms` (`[8.63, 10.17]`), `FEF-TEO = +9.8 ms` (`[8.64, 10.96]`), `PFC-FEF = +9.8 ms` (`[9.24, 10.36]`); each `p_sf = 0.001953125`, `p_bonf = 0.0078125`.
- **Paired CRN ephaptic ablation (`(HF−NF)_{α=0.02} − (HF−NF)_{α=0.0}`):** `V1 −1.39 Hz` (`p=0.172`), `V4 −1.62 Hz` (`p=0.133`), `TEO −1.88 Hz` (`t₉` CI `[-3.66, -0.09]`, `p_sf=0.078`), `FEF −1.60 Hz` (`p=0.141`), `PFC −1.27 Hz` (`p=0.156`) — no exact sign-flip significant ephaptic gain on evoked flash amplitude.

## 4. Boundary & Provenance

- Both `Mid R2 v1` (`PARTIAL_NEGATIVE`, `5/6` PASS, `100 ms` flash, `fea8b7b6`) and `Mid R2 v2` (`QUALIFIED`, `6/6` PASS, `60 ms` flash) are preserved immutably on disjoint seed sets.
- Within-model computational qualification only; zero empirical omission data accessed.

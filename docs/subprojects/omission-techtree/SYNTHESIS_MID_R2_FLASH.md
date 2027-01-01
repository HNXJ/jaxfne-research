# Synthesis: Tier 2 `Mid` — Rung 2 (`fixation flash`, `v1` — `PARTIAL_NEGATIVE`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `PARTIAL_NEGATIVE` (`5/6` noncompensatory gates `PASS`; `MR2-G2` `FAIL` solely on `PFC tail_e_hz.mean = -5.0370 Hz` vs `|mean| < 5.0 Hz`, preserved immutably without threshold relaxation)  
**Pre-exec freeze commit:** `origin/dev@fda5e427` (critic `a4e09204`, `VERDICT: ACCEPT 98/100`)  
**Parent baseline:** `Mid R1` `QUALIFIED` (`origin/dev@3fbcdfe6`, `6/6` PASS, critic `fb4b6b97` `ACCEPT 97/100`)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu`, `dt_ms = 0.1`  
**Receipt:** `works/fixation-oglo/data/techtree_mid_r2_flash_v1.json` (immutable)  
**Seeds:** `MID_R2_DEV_SEEDS_10 = [15111..15120]` (disjoint from `Mid R1` `[15101..15110]` and pilot `[15135, 15136]`; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `0` cross-area ephaptic edges (`3910` within-column pairs).

## 1. Headline Result

The frozen `Mid R1` 5-area circuit (`V1 → V4 → TEO → FEF → PFC`, `N = 225`) with a `100 ms` `V1(M, E)` luminance flash passed **`MR2-G1`, `MR2-G3`, `MR2-G4` (`G4a/G4b/G4c`), `MR2-G5`, and `MR2-G6`**, including strictly ascending `t_20` latencies across **all 4 inter-areal hops** (`10/10` seeds positive, Bonferroni-adjusted `p_bonf = 0.0078125` per hop). It **failed `MR2-G2`** by `0.037 Hz` solely on the `PFC` post-flash recovery tail (`-5.0370 Hz` vs `|mean| < 5.0 Hz`).

## 2. Gate Results (`MR2-G1..MR2-G6`)

| Gate | Status | Key Measured Evidence |
|---|---|---|
| `MR2-G1_frozen_parity_and_preflash_zero` | **PASS** | `seed=15111, n_steps=200, backend=cpu`: all 4 parity diffs `0.0`, `spike_diff_count=0`, `eph_cross_area_edges=0`; `50/50` `psth_complete=True`; `preflash_max_abs_hz=0.0` (HF & LF) |
| `MR2-G2_physiological_admissibility_and_recovery` | **FAIL** | `all_finite=True`, `max_cell_rate=13.73 Hz (< 80)`, E `5.72–7.42 Hz`, PV `7.08–9.43 Hz`; **`PFC tail_e_hz.mean = -5.0370 Hz` (CI `[-5.9148, -4.1593]`) exceeds `|mean| < 5.0 Hz` by `0.037 Hz`** (other 4 areas pass) |
| `MR2-G3_fixation_preservation` | **PASS** | `10/10` completed; `err_hf = 0.4975` (CI `[0.4423, 0.5526]`, `< 0.55`) vs `err_nf = 0.4905` (`Δ = +0.0070`, `p_sf = 0.4297`) |
| `MR2-G4a_evoked_propagation` | **PASS** | `HighFlash` evoked E `13.26–19.21 Hz` (`>> 2.0`), `10/10` positive (`p_sf = 0.001953125`) in all 5 areas |
| `MR2-G4b_ascending_latency` | **PASS** | `t_20 = {V1: 13.7, V4: 24.1, TEO: 33.2, FEF: 41.9, PFC: 50.6} ms`; all 4 hops `10/10` positive, `p_sf = 0.001953125`, `p_bonf = 0.0078125` |
| `MR2-G4c_contrast_monotonicity` | **PASS** | `0 < LowFlash < HighFlash` in all 5 areas (`LowFlash`: `V1 9.03, V4 9.03, TEO 8.54, FEF 7.69, PFC 7.01 Hz`) |
| `MR2-G5_ephaptic_dt_and_determinism` | **PASS** | `dt=0.05` (`seed=15111`): `completed=True`, `all_finite=True`, `max_rate=13.99 Hz`, all 5 evoked `> 0` (`15.28–19.44 Hz`); `max_rel_diff = 0.0` |
| `MR2-G6_visualizations_generated` | **PASS** | `mid_r2_v{0..3}_*.png` generated and visually inspected |

## 3. Evoked, Tail, and Ascending Latency Summary (`HighFlash`, `n = 10`)

| Area | `evoked_e_hz` (Hz) | `LowFlash` (Hz) | `tail_e_hz` (Hz, 95% CI) | `t_20` (ms, 95% CI) |
|---|---:|---:|---|---|
| `V1` | `19.21` | `9.03` | `-3.72` `[-4.62, -2.83]` | `13.7` `[11.3, 16.1]` |
| `V4` | `19.12` | `9.03` | `-4.55` `[-5.60, -3.49]` | `24.1` `[20.8, 27.4]` |
| `TEO` | `18.24` | `8.54` | `-4.54` `[-5.50, -3.58]` | `33.2` `[30.2, 36.2]` |
| `FEF` | `15.65` | `7.69` | `-4.69` `[-5.50, -3.89]` | `41.9` `[38.8, 45.0]` |
| `PFC` | `13.26` | `7.01` | **`-5.04` `[-5.91, -4.16]`** | `50.6` `[46.8, 54.4]` |

- **Paired adjacent-hop latency differences (`n = 10`, all `10/10` positive):** `V4-V1 = +10.4 ms` (`[9.13, 11.67]`), `TEO-V4 = +9.1 ms` (`[8.39, 9.81]`), `FEF-TEO = +8.7 ms` (`[7.87, 9.53]`), `PFC-FEF = +8.7 ms` (`[7.44, 9.96]`); each `p_sf = 0.001953125`, `p_bonf = 0.0078125`.
- **Paired CRN ephaptic ablation (`(HF−NF)_{α=0.02} − (HF−NF)_{α=0.0}`):** `V1 +0.28 Hz` (`p=0.740`), `V4 +1.09 Hz` (`p=0.305`), `TEO +2.64 Hz` (`p=0.0078`), `FEF +1.71 Hz` (`p=0.141`), `PFC −0.21 Hz` (`p=0.930`).

## 4. Mechanistic Diagnosis: Depth-Dependent Adaptation Trough

Comparing `Lite R2` (`3` areas, `100 ms` flash) against `Mid R2 v1` (`5` areas, `100 ms` flash) reveals a monotonic depth-dependent post-flash suppression inside the fixed `[+200, +500) ms` tail window:

- `Lite R2` `tail_e_hz`: `V1 = -3.57`, `V4 = -4.41`, `PFC = -4.55 Hz` (all `< 5.0 Hz`).
- `Mid R2 v1` `tail_e_hz`: `V1 = -3.72`, `V4 = -4.55`, `TEO = -4.54`, `FEF = -4.69`, `PFC = -5.04 Hz`.

In `mid_r2_v2_closed_loop.png` Panel A, the `+70 Hz` synchronous flash volley triggers a textbook AdEx spike-frequency adaptation (`b = 50 pA`, `tau_w = 500 ms`) silent pause (`~2450–2850 ms`) immediately after flash offset. Because the 5-area hierarchy adds `+37 ms` cumulative propagation delay (`V1 13.7 → PFC 50.6 ms`) and `PFC` fires at a slightly higher baseline rate (`7.42 Hz` vs `V1 5.72 Hz`), more of the adaptation trough lands inside `[+200, +500) ms` in `PFC`.

## 5. Disposition

- Preserve `Mid R2 v1` immutably as `PARTIAL_NEGATIVE` (`5/6` PASS). Zero threshold relaxation.
- Open **`Mid R2 v2`** on fresh disjoint seeds (`[15121..15126, 15137..15140]`) with a single protocol delta: shorter **`60 ms` luminance flash (`flash_duration_steps = 3`)**, keeping the circuit, amplitudes, and all `MR2-G1..MR2-G6` gates 100% unchanged.

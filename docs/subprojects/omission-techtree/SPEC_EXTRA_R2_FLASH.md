# Pre-Execution Specification: Tier 4 `Extra` — Rung 2 (`fixation flash`, 10 Areas, `N = 450`, `60 ms`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Extra R1 v2` `QUALIFIED` (`7f4cb6d5`, `6/6` PASS, `kp_sens_pA = 320.0`, `err = 0.3922`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA compilation cache enabled BEFORE importing `adexeph_tfne`/`jax`, `build_adexeph_network("extra")`, `N = 450`, `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `eph_kernel_pairs = 7820`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R2_DEV_SEEDS_10 = [17111..17120]`** (strictly disjoint from `R1 v1` `[17101..17110]`, `R1 v2` `[17301..17310]`, diagnostic `[17135..17138]`, and locked confirmatory `[17127..17134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r2_flash_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Zero-Shot Carryover Parameters (`Extra R1 v2` + `Mid/Large R2` `60 ms`)

- `EXTRA_R2_PARAMS = LiteR2Params(r1=EXTRA_R1_V2_PARAMS, flash_duration_steps=3)` (`kp_sens_pA = 320.0`, `60 ms` `V1(M,E)` flash, `evoked_window_ms = 120`, zero new parameters).
- **Pre-exec 2-seed pilot (`[17135, 17136]`, `23.32 s`, `xla_cache_enabled = true`, `evoked_window_ms = 120`):**
  - `all_completed = true`, `all_psth_complete = true`, `all_finite = true`, `preflash_max_abs_hf = 0.0`, `preflash_max_abs_lf = 0.0`.
  - `err_hf_mean = 0.4329` (`< 0.48`), `final_r_hf_mean = 0.2402`, `max_rate_hf_hz = 14.47 Hz`.
  - `ev_hf_hz` (`[0, 120) ms`): `V1 11.11`, `V2 10.42`, `V4 10.42`, `MT 11.46`, `TEO 11.46`, `TE 13.54`, `LIP 11.46`, `7A 10.07`, `FEF 9.38`, `PFC 5.90` Hz (all `> 4.0 Hz`).
  - `ev_lf_hz` (`[0, 120) ms`): `V1 3.82`, `V2 3.13`, `V4 3.13`, `MT 4.17`, `TEO 4.17`, `TE 5.56`, `LIP 5.90`, `7A 4.17`, `FEF 4.17`, `PFC 2.78` Hz (all `> 1.5 Hz`, all `< ev_hf`).
  - `tail_hf_hz`: `-2.96 .. -1.25 Hz` (all `|tail| < 3.5 Hz`).
  - `t20_hf_ms`: `[14.5, 22.0, 32.0, 41.0, 50.5, 61.5, 69.0, 78.5, 88.0, 95.5]` ms; all 9 adjacent hops strictly positive (`7.5, 10.0, 9.0, 9.5, 11.0, 7.5, 9.5, 9.5, 7.5` ms; `min_hop = 7.5 ms`).
  - `dt = 0.05` (`seed 17135`): `completed = true`, `all_finite = true`, `max_rate = 13.57 Hz`, all 10 areas `ev_120_hz ∈ [6.25, 12.50]` Hz (`> 0.0`).
  - Offline sensitivity check (`evoked_window_ms = 160` on the same recorded trials) confirmed `t20_hf_ms = [14.5, 22.0, 32.0, 41.0, 50.5, 59.5, 68.5, 79.0, 88.5, 98.5]` ms (`min_hop = 7.5 ms`, `ev_hf = 7.03–8.59 Hz`), so unchanged `evoked_window_ms = 120` is retained for exact cross-tier comparability.

## 2. Qualification Gates (`ER2-G1..ER2-G6`, Exact Unchanged `MR2-G1..MR2-G6` / `LR2-G1..LR2-G6` Thresholds)

Identical to `large_r2_flash.py:325-415,487-497,506-512` (`extra_r2_flash.py`, plus `zero_omissions_verified = true` and exact `{"V0","V1","V2","V3"}` PNG `st_size > 1000 B` check in `ER2-G6`). Zero threshold relaxation.

## 3. Visualization Upgrades & Mechanistic Scope Boundary

- **Visualizations (1-based panel labels):** Above-axes legends on `V0` Panel 2 (`pad=22`), `V1` (`pad=26`), `V2` Panel 1 (`pad=20`), and `V3` Panel 2 (`pad=22`) clear `PFC`; `V3` Panel 3 adds `1.16×` dynamic `ylim` headroom above `t₂₀` labels; `V3` Panel 1 plots all 10 colorblind-safe causal PSTHs.
- **Mechanistic boundary:** Evaluates pure spiking feedforward flash propagation across 10 laminar `AdexEph TFNE` areas (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`) during autonomous fixation — not habituation, oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

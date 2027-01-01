# Pre-Execution Specification: Tier 3 `Large` — Rung 2 (`fixation flash`, 7 Areas, `N = 315`, `60 ms`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Large R1` `QUALIFIED` (`949842db`, `6/6` PASS, critic `ACCEPT 94/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache via `enable_xla_cache()`, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R2_DEV_SEEDS_10 = [16111..16120]`** (disjoint from `Large R1` `[16101..16110]`, diagnostic `{16135, 16136}`, and locked confirmatory `[16127..16134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r2_flash_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Frozen Zero-Shot Parameters (`Mid R2 v2`, `60 ms`)

- `LARGE_R2_PARAMS = LiteR2Params(flash_duration_steps=3)` (`60 ms` `V1(M,E)` flash; exact `Mid R2 v2` transfer, zero new parameters).
- **Pre-exec 2-seed pilot (`[16135, 16136]`, `25.58 s` across `40/60/80 ms`):** `60 ms` passed all pilot checks cleanly with uniform `8.0–9.5 ms` hops across all 6 inter-area edges: `ev_hf = 11.46–12.50 Hz`, `ev_lf = 4.17–5.21 Hz`, `tail_hf = -2.08..-1.02 Hz`, `t20_hf = [10.5, 19.0, 28.0, 37.0, 46.5, 55.5, 63.5] ms`, `err_hf = 0.4533`, `2/2` completed.

## 2. Qualification Gates (`LR2-G1..LR2-G6`, Exact `MR2-G1..MR2-G6` Thresholds)

Identical to `mid_r2_flash.py:642-725` (`large_r2_flash.py:329-415`, plus `eph_cross_area_edges == 0` in `LR2-G1`). Zero threshold relaxation.

## 3. Mechanistic Scope & Boundary

Evaluates pure spiking feedforward flash propagation across 7 laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`) during autonomous fixation — not habituation, oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

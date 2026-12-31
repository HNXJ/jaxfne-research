# Pre-Execution Specification: Tier 3 `Large` — Rung 3 (`fixation longterm habituation`, 7 Areas, `N = 315`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Large R2` `QUALIFIED` (`e88f2424`, `6/6` PASS / `9/9` keys, critic `ACCEPT 96/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R3_DEV_SEEDS_10 = [16141..16150]`** (disjoint from `Large R1` `[16101..16110]`, `Large R2` `[16111..16120]`, diagnostic `{16135, 16136}`, and locked confirmatory `[16127..16134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r3_lthab_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Frozen Parameters & Pilot-Selected Lag Map

- **Parameters:** Frozen `LiteR3Params()` (`u_dep = 1.20`, `evoked_window_steps = 6`, `120 ms` window).
- **Lag map (`20 ms` steps):** **`{"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`** (`step_scaled`, selected by 2-seed pilot `[16135, 16136]`, `74.04 s`):

| Lag map | `all_h_pos` | `all_rec_pos` | `all_h_gt_c0` | `f1_hz` range | `h_drop_hz` range | `h_drop − C0` range | `rec_hz` range |
|---|---|---|---|---|---|---|---|
| **`step_scaled` (`0,0,1,1,2,2,3`)** | `True` | `True` | `True` | `15.16–17.13` | `2.26–4.51` | `3.99–6.08` | `3.99–7.47` |
| `from_r2_t20` (`0,1,1,2,2,2,3`) | `True` | `True` | `True` | `12.38–17.13` | `1.27–4.51` | `2.26–6.08` | `3.99–7.47` |
| `mid_shifted` (`0,0,0,1,1,2,2`) | `False` | `True` | `False` | `12.85–17.13` | `-0.35–4.46` | `-0.17–6.02` | `0.52–7.23` |

## 2. Qualification Gates (`LR3-G1..LR3-G6`, Exact `MR3-G1..MR3-G6` Thresholds)

Identical to `mid_r3_lthab.py:700-799` (plus `eph_cross_area_edges == 0` in `LR3-G1`). Zero threshold relaxation.

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16 s` non-reset presynaptic E→E short-term depression (`sSTD`) habituation and spontaneous recovery during autonomous fixation across 7 laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Establishes within-model habituation necessity vs `C0 (u_dep=0)` — not oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

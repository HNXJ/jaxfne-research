# Pre-Execution Specification: Tier 3 `Large` — Rung 3 `v2` (`fixation longterm habituation`, `n = 20` Power Run)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Large R3 v1` `PARTIAL_NEGATIVE` (`7cc18186`, `5/6` top-level / `7/9` keys PASS, critic `ACCEPT 99/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R3_V2_DEV_SEEDS_20 = [16161..16180]`** (`dt=0.05 ms` on `[16161..16163]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, `R3 v1` `[16141..16150]`, reserved `R4` `[16151..16160]`, diagnostic `{16135, 16136}`, and locked confirmatory `[16127..16134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r3_lthab_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r3_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Zero-Parameter-Change `n = 20` Power Rationale

In `Large R3 v1` (`n = 10`, `7cc18186`), all 7 areas passed `LR3-G4a` (habituation depth `3.39–4.35 Hz`), `LR3-G4c` (recovery `1.91–4.07 Hz`), and the `mean > 1.5 Hz` threshold of `LR3-G4b` (`+2.56` to `+3.68 Hz`), failing solely on exact sign-flip `p_sf < 0.05` in 4/7 areas (`V1` `0.070313`, `V4` `0.103516`, `LIP` `0.097656`, `PFC` `0.103516`; `sd ≈ 3.58–4.73 Hz`, `SE ≈ 1.13–1.49 Hz`). Scaling `n: 10 -> 20` with **zero model parameter change** (`u_dep = 1.20`, `120 ms` window, `step_scaled` lag map `{"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`) reduces `SE` by `√2` (`0.80–1.06 Hz`). Exact two-sided paired sign-flip p-values use vectorized `_exact_sign_flip_p_fast` (bit-identical to `_exact_sign_flip_p`).

## 2. Qualification Gates (`LR3-G1..LR3-G6`, Strictly Proportional, Zero Relaxation)

Identical to `Large R3 v1` (`mid_r3_lthab.py:700-799` + `eph_cross_area_edges == 0`), with `LR3-G4a` `h_drop_n_pos >= math.ceil(0.9 * n_seeds)` (`9/10` on `v1`, `18/20` on `v2` — strictly proportional, zero relaxation).

## 3. Mechanistic Scope & Boundary

As in `v1`, evaluates continuous `16 s` non-reset presynaptic E→E short-term depression (`sSTD`) habituation and spontaneous recovery during autonomous fixation across 7 laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Preserves `Large R3 v1` (`PARTIAL_NEGATIVE`, `7cc18186`) immutably. Does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

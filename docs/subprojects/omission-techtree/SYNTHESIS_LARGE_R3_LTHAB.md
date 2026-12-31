# Synthesis: Tier 3 `Large` — Rung 3 (`fixation longterm habituation`, `v1`, `n = 10`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`5/6` top-level gates / `7/9` gate keys PASS; **`LR3-G4_habituation_falsifier_recovery` `False`** solely via **`LR3-G4b_falsifier_separation` `False`** — every area exceeded `mean > 1.5 Hz`, `2.56–3.68 Hz`, but `p_sf` exceeded `0.05` in `V1` `0.070313`, `V4` `0.103516`, `LIP` `0.097656`, and `PFC` `0.103516` at `n = 10`; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `935e5e2d` (`origin/dev`, critic `4cad533d` `ACCEPT 97/100`)  
**Parent seal:** `Large R2` `QUALIFIED` (`e88f2424`, `6/6` PASS / `9/9` keys, critic `ACCEPT 96/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r3_lthab_v1.json`](../../../works/fixation-oglo/data/techtree_large_r3_lthab_v1.json) (`elapsed_s = 371.61 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R3_DEV_SEEDS_10 = [16141..16150]` (`dt=0.05 ms` on `[16141..16143]`; locked confirmatory `[16127..16134]` untouched)  
**Parameters:** Frozen `LiteR3Params()` (`u_dep = 1.20`, `120 ms` window), `step_scaled` lag map `{"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`.  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR3-G1..LR3-G6`, Exact Frozen `MR3-G1..MR3-G6` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `LR3-G1_frozen_parity_and_pref1_zero` | `PASS` | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, `total_aborts = 0`, all pre-F1 diffs `0.0` |
| `LR3-G2_admissibility_x_bounds_and_stationarity` | `PASS` | `all_finite = True`, `max_cell_rate_hz = 12.51 Hz`, `x_syn` within bounds, stationarity `E` mean shift `-0.11..-0.04 Hz` (`|·| < 1.5 Hz`) |
| `LR3-G3_continuous_16s_fixation` | `PASS` | `10/10` completed (`100%`), `mean_active_error = 0.2783` (`< 0.50`) |
| `LR3-G4_habituation_falsifier_recovery` | **`FAIL`** | Parent composite gate (`LR3-G4a and LR3-G4b and LR3-G4c`); fails solely on `LR3-G4b` |
| `LR3-G4a_habituation_depth` | `PASS` | All 7 areas `F1 > 5 Hz` (`15.07–17.52 Hz`), `h_drop > 2 Hz` (`3.39–4.35 Hz`), `n_pos ∈ {9, 10}/10`, `p_sf ≤ 0.005859` |
| `LR3-G4b_falsifier_separation` | **`FAIL`** | All 7 areas `h_drop − C0 > 1.5 Hz` (`2.56–3.68 Hz`), **but 4/7 missed `p_sf < 0.05` at `n = 10`:** `V1` (`0.070313`), `V4` (`0.103516`), `LIP` (`0.097656`), `PFC` (`0.103516`) |
| `LR3-G4c_spontaneous_recovery` | `PASS` | All 7 areas `rec_hz > 1.0 Hz` (`1.91–4.07 Hz`), `p_sf ≤ 0.029297` |
| `LR3-G5_ephaptic_dt_and_determinism` | `PASS` | `dt=0.05 ms` (`[16141..16143]`): completed, finite, all 7 areas `h_drop > 0` & `rec > 0`; repeat `max_rel_diff = 0.0` |
| `LR3-G6_visualizations_generated` | `PASS` | All 4 relative-path 7-area `V0–V3` figures saved (`passed = False` in `V3` title) |

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (Hz, `p_sf`) |
|---|---:|---|---:|---|---|
| `V1` | `17.52` | `3.91` (`10/10`, `0.001953`) | `1.26` | `+2.65` (`7/10`, **`0.070313`**) | `4.00` (`0.003906`) |
| `V2` | `17.22` | `4.33` (`9/10`, `0.003906`) | `0.65` | `+3.68` (`8/10`, `0.019531`) | `3.63` (`0.007813`) |
| `V4` | `16.57` | `4.35` (`10/10`, `0.003906`) | `1.57` | `+2.78` (`6/10`, **`0.103516`**) | `4.07` (`0.003906`) |
| `TEO` | `16.46` | `4.13` (`9/10`, `0.003906`) | `0.52` | `+3.61` (`8/10`, `0.019531`) | `2.44` (`0.015625`) |
| `LIP` | `16.16` | `4.24` (`10/10`, `0.001953`) | `1.68` | `+2.56` (`6/10`, **`0.097656`**) | `3.15` (`0.009766`) |
| `FEF` | `15.07` | `3.39` (`9/10`, `0.005859`) | `-0.25` | `+3.65` (`8/10`, `0.007813`) | `1.91` (`0.029297`) |
| `PFC` | `15.32` | `3.81` (`10/10`, `0.001953`) | `1.25` | `+2.56` (`7/10`, **`0.103516`**) | `2.16` (`0.011719`) |

## 3. Diagnostic Interpretation & Mechanistic Scope

- **Diagnostic note:** All 7 areas exhibit consistent habituation depth (`3.39–4.35 Hz`), spontaneous recovery (`1.91–4.07 Hz`), and positive `Full − C0` effect sizes (`+2.56` to `+3.68 Hz`, well above `> 1.5 Hz`), with between-seed `sd ≈ 3.58–4.73 Hz` (`SE ≈ 1.13–1.49 Hz` at `n = 10`). This matches a sample-size power limitation rather than a failed habituation mechanism.
- **Mechanistic Scope & Boundary:** Evaluates continuous `16 s` non-reset presynaptic E→E short-term depression (`sSTD`) during autonomous fixation across 7 laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Preserved as **`PARTIAL_NEGATIVE`** — does not yet pass frozen `LR3-G4b` falsifier significance across all 7 areas, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r3_v0_schematic.png`](figures/large_r3_v0_schematic.png)
- `V1`: [`figures/large_r3_v1_spont_raster.png`](figures/large_r3_v1_spont_raster.png)
- `V2`: [`figures/large_r3_v2_closed_loop.png`](figures/large_r3_v2_closed_loop.png)
- `V3`: [`figures/large_r3_v3_atlas.png`](figures/large_r3_v3_atlas.png) *(honestly titled `passed = False`; clean non-overlapping legends)*

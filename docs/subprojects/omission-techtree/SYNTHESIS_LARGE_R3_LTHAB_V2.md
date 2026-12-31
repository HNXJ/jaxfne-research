# Synthesis: Tier 3 `Large` — Rung 3 `v2` (`fixation longterm habituation`, `n = 20`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`4/6` top-level gates / `5/9` gate keys PASS; `4/9` `False`** — `LR3-G1` failed on `total_aborts = 2` outside `per_seed_hab_full`, `LR3-G4` composite failed via `LR3-G4a` [`FEF` & `PFC` `17/20 < 18/20`] and `LR3-G4b` [`FEF` `+1.65 Hz, p_sf = 0.116833`]; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `6f6e97ab` (`origin/dev`, critic `1e4c0e21` `ACCEPT 96/100`)  
**Parent seal:** `Large R3 v1` `PARTIAL_NEGATIVE` (`7cc18186`, `5/6` top-level / `7/9` keys PASS, critic `ACCEPT 99/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r3_lthab_v2.json`](../../../works/fixation-oglo/data/techtree_large_r3_lthab_v2.json) (`elapsed_s = 656.32 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R3_V2_DEV_SEEDS_20 = [16161..16180]` (`dt=0.05 ms` on `[16161..16163]`; locked confirmatory `[16127..16134]` untouched)  
**Parameters:** Frozen `LiteR3Params()` (`u_dep = 1.20`, `120 ms` window), `step_scaled` lag map `{"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`.  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR3-G1..LR3-G6`, All 9 Keys, Strictly Proportional `18/20` Rule)

| Gate | Result | Evidence |
|---|---|---|
| `LR3-G1_frozen_parity_and_pref1_zero` | **`FAIL`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, all pre-F1 diffs `0.0`, **but `total_aborts = 2`** across the 120 `dt=0.1` trials (`per_seed_hab_full` has `0` aborts; arm breakdown of the 2 aborts is not serialized) |
| `LR3-G2_admissibility_x_bounds_and_stationarity` | `PASS` | `all_finite = True`, `max_cell_rate_hz = 12.53 Hz`, `x_syn` in bounds, stationarity passed |
| `LR3-G3_continuous_16s_fixation` | `PASS` | `hab_full`: `20/20` completed (`100%`), `mean_active_error = 0.2671` (`< 0.50`) |
| `LR3-G4_habituation_falsifier_recovery` | **`FAIL`** | Composite gate (`LR3-G4a and LR3-G4b and LR3-G4c`); fails on `LR3-G4a` and `LR3-G4b` |
| `LR3-G4a_habituation_depth` | **`FAIL`** | `V1–LIP` pass (`18–20/20`), **but `FEF` (`17/20`) and `PFC` (`17/20`) miss proportional `>= 18/20`** by 1 seed each |
| `LR3-G4b_falsifier_separation` | **`FAIL`** | **6/7 areas pass** (`V1, V2, V4, TEO, LIP, PFC`, `p_sf ≤ 0.017450`), **but `FEF` misses `p_sf < 0.05` (`+1.65 Hz, 14/20, p_sf = 0.116833`)** |
| `LR3-G4c_spontaneous_recovery` | `PASS` | All 7 areas `rec_hz > 1.0 Hz` (`2.74–4.17 Hz`), `p_sf ≤ 0.000229` |
| `LR3-G5_ephaptic_dt_and_determinism` | `PASS` | `dt=0.05 ms` (`[16161..16163]`): completed, finite, all 7 areas `h_drop > 0` & `rec > 0`; repeat `max_rel_diff = 0.0` |
| `LR3-G6_visualizations_generated` | `PASS` | All 4 relative-path 7-area `V0–V3` figures saved (`passed = False` in `V3` title) |

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (Hz, `p_sf`) |
|---|---:|---|---:|---|---|
| `V1` | `18.28` | `4.77` (`20/20`, `1.91e-6`) | `0.16` | `+4.62` (`18/20`, `1.34e-5`) | `3.96` (`3.81e-6`) |
| `V2` | `17.21` | `4.90` (`19/20`, `3.81e-6`) | `0.98` | `+3.92` (`16/20`, `2.40e-4`) | `3.58` (`3.62e-5`) |
| `V4` | `17.08` | `5.10` (`19/20`, `5.72e-6`) | `0.57` | `+4.54` (`17/20`, `1.16e-4`) | `4.17` (`5.72e-6`) |
| `TEO` | `15.56` | `4.14` (`18/20`, `1.53e-5`) | `1.08` | `+3.06` (`16/20`, `0.003588`) | `3.08` (`1.49e-4`) |
| `LIP` | `16.17` | `4.66` (`19/20`, `1.53e-5`) | `0.81` | `+3.85` (`17/20`, `3.76e-4`) | `3.85` (`2.67e-5`) |
| `FEF` | `13.78` | `3.08` (**`17/20`**, `2.42e-4`) | `1.43` | `+1.65` (`14/20`, **`0.116833`**) | `2.74` (`2.29e-4`) |
| `PFC` | `14.42` | `3.37` (**`17/20`**, `1.13e-4`) | `0.99` | `+2.38` (`16/20`, `0.017450`) | `3.25` (`5.53e-5`) |

## 3. Diagnostic Finding & Mechanistic Scope

- **Hierarchical `sSTD` attenuation across 6–7 feedforward hops:** Doubling `n` from `10 -> 20` resolved `V1, V4, LIP, PFC` (`p_sf ≤ 0.017450`), revealing a genuine depth-dependent attenuation at `FEF` (`hop 5`) and `PFC` (`hop 6`): `Full` habituation drops from `4.14–5.10 Hz` (`V1–LIP`) to `3.08–3.37 Hz` (`FEF–PFC`, `17/20`), while `C0` (`u_dep = 0`) baseline drift reaches its highest value in `FEF` (`1.43 Hz`), compressing `FEF` `Full − C0` to `+1.65 Hz` (`p_sf = 0.116833`). In addition, `2` non-terminal gaze aborts occurred across the `120` `dt=0.1` trials (outside `per_seed_hab_full`, exact arm not serialized).
- **Mechanistic Scope & Boundary:** Evaluates continuous `16 s` non-reset presynaptic E→E short-term depression (`sSTD`) during autonomous fixation across 7 laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Both `Large R3 v1` (`7cc18186`) and `Large R3 v2` are preserved immutably as **`PARTIAL_NEGATIVE`**. Does not establish full 7-area `sSTD` falsifier qualification, oddball/omission/WM capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r3_v2_v0_schematic.png`](figures/large_r3_v2_v0_schematic.png)
- `V1`: [`figures/large_r3_v2_v1_spont_raster.png`](figures/large_r3_v2_v1_spont_raster.png)
- `V2`: [`figures/large_r3_v2_v2_closed_loop.png`](figures/large_r3_v2_v2_closed_loop.png)
- `V3`: [`figures/large_r3_v2_v3_atlas.png`](figures/large_r3_v2_v3_atlas.png) *(honestly titled `passed = False`; `95% z=1.96 CI`)*

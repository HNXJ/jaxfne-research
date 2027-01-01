# Pre-Execution Specification: Tier 3 `Large` — Rung 3 `v3` (`fixation longterm habituation`, `r_set_hz = 11.5 Hz`, `n = 20`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Large R3 v1` `PARTIAL_NEGATIVE` (`7cc18186`, `5/6` top-level / `7/9` keys PASS, critic `ACCEPT 99/100`) · `Large R3 v2` `PARTIAL_NEGATIVE` (`3175ef82`, `4/6` top-level / `5/9` keys PASS, critic `ACCEPT 96/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`, `5474` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R3_V3_DEV_SEEDS_20 = [16181..16200]`** (`dt=0.05 ms` on `[16181..16183]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, `R3 v1` `[16141..16150]`, reserved `R4` `[16151..16160]`, `R3 v2` `[16161..16180]`, reserved `R5–R8` `[16201..16300]`, diagnostic `{16135, 16136}`, and locked confirmatory `[16127..16134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r3_lthab_v3.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r3_v3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed Diagnostic Basis

**Single principal delta relative to `Large R3 v2` (`3175ef82`):**
- **`r_set_hz`: `14.0 -> 11.5 Hz`** (`LARGE_R3_V3_PARAMS = LiteR3Params(r_set_hz=11.5)`).
- Strictly unchanged: `u_dep = 1.20 /(Hz·s)`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `x_min = 0.45`, `flash_pA = 180.0 pA`, `evoked_window_steps = 6` (`120 ms`), `LARGE_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`, all `LiteR1Params`, and all `9` `LR3-G1..LR3-G6` gate thresholds.

**Spent-seed diagnostic evidence on `[16161..16180]` (zero fresh seeds touched):**
1. **Why not raise `u_dep`:** On the 10-seed slice `[16161..16170]`, increasing `u_dep` (`1.60`, `1.80`) lowered `F1` and `Full − C0` (only `3/7` areas passed `p_sf < 0.05` under `lag_v2`) and triggered `1` `hab_full` abort each, echoing `Mid R3 v2` (`u_dep = 2.40`).
2. **Why `r_set_hz = 11.5 Hz`:** On the `7`-area circuit, spontaneous E rates sit at `4.25–5.00 Hz`, leaving `> 6 Hz` headroom below `r_set_hz = 11.5 Hz` (`max|stat_E| = 0.084 Hz`, `max_cell_rate = 12.41 Hz`, `err_hab = 0.2700`, `0` `hab_full`/`no_flash_hab` aborts). Across all `20` spent seeds `[16161..16180]` with unchanged `lag_v2`, `r_set_hz = 11.5 Hz` cleared `exact_G4 = True`: `h_drop = 3.61–4.71 Hz` (`20/20` in `V1, V2, V4, TEO, LIP, PFC`; `19/20` in `FEF`), `Full − C0 = +2.18..+4.43 Hz` (all `p_sf <= 0.04187`), and `rec = 2.23–3.83 Hz` (all `p_sf <= 0.00197`). By comparison, `r_set_hz = 12.0 Hz` produced `1` `hab_full` abort and missed `n_pos >= 18/20` in `FEF` and `PFC`.
3. **Abort provenance in `Large R3 v2` & observability fix:** Replay of `[16161..16180]` reproduced `total_aborts = 2` exactly: both occurred on seed `16166` in the `u_dep = 0` (`c0_fast_only` and `no_flash_c0`) arms due to an identical pre-flash initial-acquisition overshoot (`first_acq_step = 99`, excursion `r > 1.0` over steps `172..221`, `peak_r = 1.3889` at `t = 3.98 s`, then `completed = True`). `Large R3 v3` adds per-arm `n_aborted` in `arms[arm]` and `pref1_leakage_g1.per_arm_aborts` while keeping `LR3-G1` (`total_aborts == 0`) strictly unrelaxed.

## 2. Qualification Gates (`LR3-G1..LR3-G6`, All 9 Keys Strictly Unchanged)

Identical to `Large R3 v1` and `Large R3 v2` (`large_r3_lthab.py`), with strictly proportional `LR3-G4a` `h_drop_n_pos >= math.ceil(0.9 * 20) == 18` and strict `total_aborts == 0` in `LR3-G1`:
- `LR3-G1_frozen_parity_and_pref1_zero`
- `LR3-G2_admissibility_x_bounds_and_stationarity`
- `LR3-G3_continuous_16s_fixation`
- `LR3-G4_habituation_falsifier_recovery` (composite: `LR3-G4a and LR3-G4b and LR3-G4c`)
- `LR3-G4a_habituation_depth` (`F1 > 5.0`, `h_drop > 2.0`, `n_pos >= 18/20`, `p_sf < 0.05` all 7 areas)
- `LR3-G4b_falsifier_separation` (`Full − C0 > 1.5`, `p_sf < 0.05` all 7 areas)
- `LR3-G4c_spontaneous_recovery` (`rec_hz > 1.0`, `p_sf < 0.05` all 7 areas)
- `LR3-G5_ephaptic_dt_and_determinism`
- `LR3-G6_visualizations_generated`

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16 s` non-reset presynaptic E→E short-term depression (`sSTD`) habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Preserves `Large R3 v1` (`7cc18186`) and `Large R3 v2` (`3175ef82`) `PARTIAL_NEGATIVE` receipts immutably. Note that the rare `u_dep = 0` pre-flash abort risk observed on spent seed `16166` (`1/20`) remains unrelaxed under `LR3-G1`. Does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

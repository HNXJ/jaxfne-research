# Pre-Execution Specification: Tier 3 `Large` — Rung 3 `v4` (`fixation longterm habituation`, `r1.motor_gain = 0.35`, `n = 20`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Large R3 v1` `PARTIAL_NEGATIVE` (`7cc18186`, `5/6` top-level / `7/9` keys PASS, critic `ACCEPT 99/100`) · `Large R3 v2` `PARTIAL_NEGATIVE` (`3175ef82`, `4/6` top-level / `5/9` keys PASS, critic `ACCEPT 96/100`) · `Large R3 v3` `PARTIAL_NEGATIVE` (`e2981308`, `4/6` top-level / `4/9` keys PASS, critic `ACCEPT 96/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`, `5474` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R3_V4_DEV_SEEDS_20 = [16301..16320]`** (`dt=0.05 ms` on `[16301..16303]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, locked confirmatory `[16127..16134]`, diagnostic `{16135, 16136}`, `R3 v1` `[16141..16150]`, reserved `R4` `[16151..16160]`, `R3 v2` `[16161..16180]`, `R3 v3` `[16181..16200]`, and reserved `R5–R8` `[16201..16300]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r3_lthab_v4.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r3_v4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Delayed-Loop Control Basis

**Single principal delta relative to `Large R3 v2` (`3175ef82`):**
- **`r1.motor_gain`: `0.45 -> 0.35`** (`LARGE_R3_V4_PARAMS = LiteR3Params(r1=LiteR1Params(motor_gain=0.35))`).
- Reverts `v3`'s failed `r_set_hz = 11.5 Hz` back to exact frozen `LiteR3Params`: `u_dep = 1.20 /(Hz·s)`, `r_set_hz = 14.0 Hz`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `x_min = 0.45`, `flash_pA = 180.0 pA`, `evoked_window_steps = 6` (`120 ms`), `LARGE_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`, all other `LiteR1Params`, and all `9` `LR3-G1..LR3-G6` gate thresholds strictly unchanged.

**Delayed-loop control-theory rationale & spent-seed diagnostic evidence:**
1. **Loop-delay mismatch (`Lite` → `Large`):** The `7`-area `Large` hierarchy has `~68 ms` sensory-to-motor delay (`Large R2` `t_20(PFC) = 67.9 ms`) versus `~30 ms` in `3`-area `Lite`, making `Lite`'s `motor_gain = 0.45` slightly underdamped during continuous `16 s` closed-loop hold. On two independent `n = 20` cohorts (`[16161..16180]` and `[16181..16200]`), `u_dep = 0` (`C0`) produced `~1/20` pre-flash acquisition overshoot aborts (`seed 16166`, `peak_r = 1.3889` at `t = 3.98 s`; `seed 16186`, `peak_r = 1.2962` at `t = 3.82 s`), and `v3`'s `hab_full` aborted on `seed 16185` (`peak_r = 1.1514` at `t = 9.62 s`).
2. **Spent-seed control triage & 20-seed screen (zero fresh seeds touched):**
   - Hard-seed triage (`[16166, 16185, 16186]`, `hab` & `c0`): `base` (`2` aborts), `kd_080` (`1` abort on `16185`), `tau_060` (`0/6`), `mg_035` (`0/6`), `mg_030` (`0/6`).
   - Full `20`-seed `[16161..16180]` replay (`hab, nf_hab, c0, nf_c0`, frozen `u_dep = 1.20, r_set_hz = 14.0 Hz`, `lag_v2`): `tau_060` failed with `3` aborts (`hab=1, c0=1, nf_c0=1`, `rec = NaN`); **`mg_035` eliminated all aborts (`0/80`), improved `16 s` fixation (`err_hab = 0.2588`), kept `max_cell_rate = 12.57 Hz` & `max|stat_E| = 0.171 Hz`, and cleared `exact_G4 = True` with `20/20` positive `h_drop` in ALL `7` areas (`3.04–5.58 Hz`), `Full − C0 = +1.90..+4.46 Hz` (`p_sf <= 0.01568`), and `rec = 1.88–3.90 Hz` (`p_sf <= 0.01270`).**
3. **Explicit `1.0 s` `Large R1` initial-slew trade-off:** On the short `1.0 s` `Large R1` task (`[16101..16110]`), `motor_gain = 0.35` completed `10/10` trials with `mean_active_error = 0.5026` (slightly exceeding `LR1-G3 < 0.50`, vs `0.4938` at `0.45`, slower initial slew from `r = 3.5`). `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`; `motor_gain = 0.35` is scoped strictly to long-horizon (`16 s`) Tier 3 closed-loop hold.

## 2. Qualification Gates (`LR3-G1..LR3-G6`, All 9 Keys Strictly Unchanged)

Identical to `Large R3 v1–v3` (`large_r3_lthab.py`), with `total_aborts == 0` in `LR3-G1` and `h_drop_n_pos >= math.ceil(0.9 * 20) == 18` in `LR3-G4a`:
- `LR3-G1_frozen_parity_and_pref1_zero` (`per_arm_aborts` serialized verbatim)
- `LR3-G2_admissibility_x_bounds_and_stationarity`
- `LR3-G3_continuous_16s_fixation`
- `LR3-G4_habituation_falsifier_recovery` (`LR3-G4a and LR3-G4b and LR3-G4c`)
- `LR3-G4a_habituation_depth` (`F1 > 5.0`, `h_drop > 2.0`, `n_pos >= 18/20`, `p_sf < 0.05` all 7 areas)
- `LR3-G4b_falsifier_separation` (`Full − C0 > 1.5`, `p_sf < 0.05` all 7 areas)
- `LR3-G4c_spontaneous_recovery` (`rec_hz > 1.0`, `p_sf < 0.05` all 7 areas)
- `LR3-G5_ephaptic_dt_and_determinism`
- `LR3-G6_visualizations_generated`

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`) with damped closed-loop gain `r1.motor_gain = 0.35`. Preserves `Large R3 v1` (`7cc18186`), `v2` (`3175ef82`), and `v3` (`e2981308`) `PARTIAL_NEGATIVE` receipts immutably. Does not retroactively modify `Large R1`/`R2`, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

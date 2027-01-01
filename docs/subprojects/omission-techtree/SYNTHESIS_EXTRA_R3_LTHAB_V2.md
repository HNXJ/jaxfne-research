# Synthesis: Tier 4 `Extra` — Rung 3 `v2` (`fixation longterm habituation`, `r1.motor_gain = 0.25`, `n = 20`) — `PARTIAL_NEGATIVE`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`4/6` top-level gates / `6/9` gate keys `PASS`**; **`119/120` main trials (`0` aborts on completed trials; `seed 17317` aborted once and did not complete) + `6/6` `dt = 0.05 ms` trials (`0` aborts) completed**, **all `10/10` areas pass `ER3-G4a` and `ER3-G4b`**, **sole failure: `seed 17317` in `hab_full` experienced `1` transient excursion abort and hit the `23.0 s` cap before `F_rec`**, producing missing-slot `F_rec = NaN` that propagated into all `10` areas' `rec_hz` mean / `rec_p_sf`, `V3` Panel A `F_rec` tick, and `V3` Panel C)  
**Pre-exec freeze SHA:** `706984307dc6eedf28e40d75c352cf78d292f030`  
**Parent seal:** `Extra R3 v1` (`6b7c44ec`, `PARTIAL_NEGATIVE` preserved: `4/6` top-level / `6/9` gate keys PASS)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r3_lthab_v2.json`](../../../works/fixation-oglo/data/techtree_extra_r3_lthab_v2.json) (`elapsed_s = 1089.49 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `all_finite = true` across all `120` main + `6` `dt=0.05` trials)  
**Seeds:** `EXTRA_R3_V2_DEV_SEEDS_20 = [17311..17330]` (`dt = 0.05 ms` on `[17311..17313]`; locked confirmatory `[17127..17134]` untouched)  
**Single principal delta vs `v1` (`6b7c44ec`):** **`r1.motor_gain: 0.30 -> 0.25`** (`kp_sens_pA = 320.0`, `kd_sens_pA = 55.0`, `flash_pA = 250.0 pA`, `u_dep = 1.20`, `r_set_hz = 14.0`, `x_min = 0.45`, `120 ms` window, `EXTRA_R3_AREA_LAG_STEPS`, and all `9` gate thresholds unchanged).  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER3-G1..ER3-G6`, All 9 Keys, Strictly Unrelaxed)

| Gate | Result | Evidence |
|---|---|---|
| `ER3-G1_frozen_parity_and_pref1_zero` | **`FAIL`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `c0/alpha0_minus_no_max_abs_hz = 0.0`, **but `total_aborts = 1`, `all_psth_complete = False`, `hab_minus_no_max_abs_hz = 7.5 Hz`** (`hab_full = 1` [`seed 17317`]; all other `5` arms `= 0`) |
| `ER3-G2_admissibility_x_bounds_and_stationarity` | **`PASS`** | `all_finite = True` (neural trajectories finite), `max_cell_rate_hz = 12.90 Hz`, `x_syn ∈ [0.45, 1.0]`, mean `E = 4.42–5.11 Hz`, mean `PV = 7.59–9.51 Hz`, `NoFlash` E stationarity `-0.022..+0.020 Hz`, PV `-0.022..+0.176 Hz` |
| `ER3-G3_continuous_16s_fixation` | **`PASS`** | `hab_full`: `19/20` completed (`95% >= 90%`), `mean_active_error = 0.2049` (`< 0.50`); all other `5` arms `20/20` (`err = 0.1400–0.1966`) |
| `ER3-G4_habituation_falsifier_recovery` | **`FAIL`** | Composite gate (`ER3-G4a and ER3-G4b and ER3-G4c`): `False` (`ER3-G4c` failed due to `seed 17317` `F_rec = NaN`) |
| `ER3-G4a_habituation_depth` | **`PASS`** | **ALL `10/10` areas pass:** `F1 = 15.90–20.10 Hz` (`> 5.0`), `h_drop = 3.75–6.52 Hz` (`> 2.0`), `n_pos = 18–20/20` (`>= 18/20`), `p_sf ≤ 1.14e-5` |
| `ER3-G4b_falsifier_separation` | **`PASS`** | **ALL `10/10` areas pass:** `Full − C0 = +3.06..+7.07 Hz` (`> 1.5`), `n_pos = 16–20/20`, `p_sf ≤ 7.23e-4` |
| `ER3-G4c_spontaneous_recovery` | **`FAIL`** | `seed 17317` hit the `23.0 s` cap before `F_rec`, yielding missing-slot `F_rec = NaN` -> `rec_hz = NaN`, `rec_p_sf = NaN` across all `10` areas (on the `19` complete seeds, `rec_n_pos = 17–19/20`, `PFC = 17/20`) |
| `ER3-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17311..17313]`): `6/6` completed, **`0/6` aborts**, finite, all `10` areas `h_drop = 4.05–6.71 Hz` & `rec = 3.94–7.10 Hz` (`PFC rec = +3.94 Hz`); repeat `max_rel_diff = 0.0` |
| `ER3-G6_visualizations_generated` | **`PASS`** | All `4` relative-path 10-area `V0–V3` figures saved and visually inspected (`passed = False` in `V3` suptitle; `V3` Panel C blank due to `F_rec = NaN` from incomplete `seed 17317`) |

*H3 arithmetic reconciliation:* Top-level gates `ER3-G1..G6` = **`4/6` PASS** (`G2, G3, G5, G6`). All `9` gate keys = **`6/9` PASS** (`G2, G3, G4a, G4b, G5, G6`). `sum(per_arm_aborts.values()) = 1+0+0+0+0+0 = 1 == total_aborts`. `sum(arms.*.n_completed) = 119/120`, `sum(arms.*.n_aborted) = 1`.

*`NaN` provenance note:* Every neural simulation returned `all_finite = True` (`max_cell_rate_hz = 12.90 Hz`, `0` `Infinity` entries). All `240` bare `NaN` entries in `techtree_extra_r3_lthab_v2.json` originate solely from the unfilled `F_rec` slot of incomplete `seed 17317` (`completed = False`, `psth_complete = False`, `final_radius = 0.2396`, `mean_active_error = 0.3097`), propagating into `F_rec`, `rec_hz`, `rec_p_sf`, `recovery_fraction`, `ephaptic_ablation_g5.rec_*`, `V3` Panel A's `F_rec` tick, and `V3` Panel C.

---

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_n_pos` (`/20`) | `rec_hz` / `rec_p_sf` |
|---|---:|---|---:|---|---:|---|
| `V1` | `20.10` | `3.75` (`19/20`, `1.14e-5`) | `0.69` | `+3.06` (`18/20`, `8.39e-5`) | `18` | `NaN` (`seed 17317` missing `F_rec`) |
| `V2` | `19.32` | `5.12` (`20/20`, `1.91e-6`) | `-0.34` | `+5.46` (`20/20`, `1.91e-6`) | `19` | `NaN` (`seed 17317` missing `F_rec`) |
| `V4` | `18.92` | `4.97` (`19/20`, `9.54e-6`) | `0.25` | `+4.72` (`19/20`, `3.24e-5`) | `18` | `NaN` (`seed 17317` missing `F_rec`) |
| `MT` | `18.99` | `6.52` (`20/20`, `1.91e-6`) | `-0.55` | `+7.07` (`20/20`, `1.91e-6`) | `19` | `NaN` (`seed 17317` missing `F_rec`) |
| `TEO` | `18.56` | `5.91` (`19/20`, `3.81e-6`) | `-0.59` | `+6.50` (`19/20`, `7.63e-6`) | `19` | `NaN` (`seed 17317` missing `F_rec`) |
| `TE` | `18.18` | `6.49` (`20/20`, `1.91e-6`) | `-0.06` | `+6.55` (`20/20`, `3.81e-6`) | `19` | `NaN` (`seed 17317` missing `F_rec`) |
| `LIP` | `17.51` | `5.88` (`19/20`, `3.81e-6`) | `-0.23` | `+6.11` (`17/20`, `2.67e-5`) | `19` | `NaN` (`seed 17317` missing `F_rec`) |
| `7A` | `17.00` | `5.79` (`20/20`, `1.91e-6`) | `0.46` | `+5.33` (`19/20`, `3.81e-6`) | `18` | `NaN` (`seed 17317` missing `F_rec`) |
| `FEF` | `16.38` | `5.31` (`18/20`, `9.54e-6`) | `0.82` | `+4.48` (`16/20`, `7.23e-4`) | `18` | `NaN` (`seed 17317` missing `F_rec`) |
| `PFC` | `15.90` | `5.09` (`20/20`, `1.91e-6`) | `0.81` | `+4.28` (`19/20`, `2.48e-5`) | `17` | `NaN` (`seed 17317` missing `F_rec`) |

- **Fixation flash-cost diagnostic:** `fixation_delta` (`hab_full − no_flash_hab`) = `+0.0635` (`sd = 0.0408`, `p_sf = 1.91e-6`).
- **Ephaptic coupling diagnostic (`ER3-G5`):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.0483` (`sd = 0.0443`, `p_sf = 2.40e-4`).

---

## 3. Mechanistic Interpretation & Next Step (`Extra R3 v3`)

1. **Strong habituation & falsifier separation, `~1%` rare excursion abort tail:** On unseen seeds `[17311..17330]`, `motor_gain = 0.25` strengthened `h_drop` (`3.75–6.52 Hz`, `PFC +5.09 Hz`), `Full − C0` (`+3.06..+7.07 Hz`, `p_sf ≤ 7.23e-4`), and eliminated `C0` aborts (`0/40`), but still suffered `1` abort in `120` trials (`seed 17317` `hab_full`).
2. **Next action (`diag_extra_r3_v3.py`):** Preserve this `v2` receipt and its `V0–V3` figures immutably. Run a two-stage hard-seed + 40-seed `max_r_after_acq` stability-margin diagnostic across spent seeds `[17141..17160] + [17311..17330]` (zero fresh seeds touched) comparing single `r1` deltas relative to `v2` (`kd070`, `kd085`, `mg020`, `kp260`), requiring `0/160` aborts, `worst_max_r_after_acq < 0.90`, and exact `G4a/G4b/G4c` PASS on both 20-seed sub-cohorts independently before freezing `Extra R3 v3` on fresh disjoint seeds `[17331..17350]`.

---

## 4. Visualizations

- `V0`: [`figures/extra_r3_v2_v0_schematic.png`](figures/extra_r3_v2_v0_schematic.png)
- `V1`: [`figures/extra_r3_v2_v1_spont_raster.png`](figures/extra_r3_v2_v1_spont_raster.png)
- `V2`: [`figures/extra_r3_v2_v2_closed_loop.png`](figures/extra_r3_v2_v2_closed_loop.png)
- `V3`: [`figures/extra_r3_v2_v3_atlas.png`](figures/extra_r3_v2_v3_atlas.png) *(titled `passed = False, kp=320, r_set=14.0 Hz, fl=250 pA, mg=0.25, seeds = 17311..17330, n=20`; Panel A stops at `F6` and Panel C is blank due to missing `F_rec` slot from incomplete `seed 17317`)*

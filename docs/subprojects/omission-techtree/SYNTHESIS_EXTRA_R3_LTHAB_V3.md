# Synthesis: Tier 4 `Extra` — Rung 3 `v3` (`fixation longterm habituation`, `r1.motor_gain = 0.20`, `n = 20`) — `QUALIFIED`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`QUALIFIED`** (**`6/6` top-level gates / `9/9` gate keys `PASS`**; **`0/120` main + `0/6` `dt = 0.05 ms` aborts**, **`18–20/20` positive `h_drop` across all `10` areas [`p_sf ≤ 7.63e-6`]**, **`Full − C0 = +4.13..+6.37 Hz` [`p_sf ≤ 3.59e-4`]**, **`rec_hz = 3.55–5.27 Hz` [`17–19/20`, `p_sf ≤ 7.63e-5`, `recovery_fraction = 0.825–0.956`]**, `repeat_max = 0.0`, `NO_NONFINITE`)  
**Pre-exec freeze SHA:** `560ae792e0f986357b44c872139b2653a0599d58`  
**Parent seals:** `Extra R3 v1` (`6b7c44ec`, `PARTIAL_NEGATIVE` preserved) · `Extra R3 v2` (`c40f15c1`, `PARTIAL_NEGATIVE` preserved)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r3_lthab_v3.json`](../../../works/fixation-oglo/data/techtree_extra_r3_lthab_v3.json) (`elapsed_s = 914.88 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R3_V3_DEV_SEEDS_20 = [17331..17350]` (`dt = 0.05 ms` on `[17331..17333]`; locked confirmatory `[17127..17134]` untouched)  
**Single principal delta vs `v2` (`c40f15c1`):** **`r1.motor_gain: 0.25 -> 0.20`** (`kp_sens_pA = 320.0`, `kd_sens_pA = 55.0`, `flash_pA = 250.0 pA`, `u_dep = 1.20`, `r_set_hz = 14.0`, `x_min = 0.45`, `120 ms` window, `EXTRA_R3_AREA_LAG_STEPS`, and all `9` gate thresholds strictly unchanged).  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER3-G1..ER3-G6`, All 9 Keys, Strictly Unrelaxed)

| Gate | Result | Evidence |
|---|---|---|
| `ER3-G1_frozen_parity_and_pref1_zero` | **`PASS`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, **`total_aborts = 0`** (all `6` arms `= 0`), `hab/c0/alpha0_minus_no_max_abs_hz = 0.0` |
| `ER3-G2_admissibility_x_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, `max_cell_rate_hz = 12.89 Hz`, `x_syn ∈ [0.45, 1.0]` (`C0` pinned at `1.0`), mean `E = 4.47–5.11 Hz`, mean `PV = 7.57–9.52 Hz`, `NoFlash` E stationarity `-0.052..+0.018 Hz`, PV `-0.072..+0.111 Hz` |
| `ER3-G3_continuous_16s_fixation` | **`PASS`** | `hab_full`: `20/20` completed (`100%`), `mean_active_error = 0.2076` (`< 0.50`); all `6` arms `20/20` (`err = 0.1385–0.2076`) |
| `ER3-G4_habituation_falsifier_recovery` | **`PASS`** | Composite gate (`ER3-G4a and ER3-G4b and ER3-G4c`): `True` |
| `ER3-G4a_habituation_depth` | **`PASS`** | **ALL `10/10` areas pass:** `F1 = 15.61–20.68 Hz` (`> 5.0`), `h_drop = 4.27–5.83 Hz` (`> 2.0`), **`n_pos = 18–20/20`** (`>= 18/20`), `p_sf ≤ 7.63e-6` |
| `ER3-G4b_falsifier_separation` | **`PASS`** | **ALL `10/10` areas pass:** `Full − C0 = +4.13..+6.37 Hz` (`> 1.5`), `n_pos = 15–19/20`, `p_sf ≤ 3.59e-4` |
| `ER3-G4c_spontaneous_recovery` | **`PASS`** | **ALL `10/10` areas pass:** `rec_hz = 3.55–5.27 Hz` (`> 1.0`), `n_pos = 17–19/20`, **`p_sf ≤ 7.63e-5`** (`recovery_fraction = 0.825–0.956`) |
| `ER3-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17331..17333]`): `6/6` completed, **`0/6` aborts**, finite, all `10` areas `h_drop = 4.24–5.83 Hz` & `rec = 3.63–5.32 Hz`; repeat `max_rel_diff = 0.0` |
| `ER3-G6_visualizations_generated` | **`PASS`** | All `4` relative-path 10-area `V0–V3` figures saved and visually inspected (`passed = True, kp=320, r_set=14.0 Hz, fl=250 pA, mg=0.20` in `V3` suptitle; zero overlap/clipping, distinct Tol wine `#882255` for `TE`) |

*H3 arithmetic reconciliation:* Top-level gates `ER3-G1..G6` = **`6/6` PASS**. All `9` gate keys = **`9/9` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `sum(arms.*.n_completed) = 120/120`, `sum(arms.*.n_aborted) = 0`. `0` `NaN`/`Infinity` entries (`NO_NONFINITE`).

---

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (`n_pos`, `p_sf`) | `rec / h_drop` |
|---|---:|---|---:|---|---|---:|
| `V1` | `20.68` | `4.31` (`19/20`, `3.81e-6`) | `0.13` | `+4.18` (`17/20`, `2.17e-4`) | `3.55` (`18/20`, `2.10e-5`) | `0.825` |
| `V2` | `19.36` | `5.05` (`19/20`, `3.81e-6`) | `-0.65` | `+5.70` (`18/20`, `3.62e-5`) | `4.18` (`19/20`, `9.54e-6`) | `0.828` |
| `V4` | `19.11` | `4.92` (`18/20`, `7.63e-6`) | `-0.18` | `+5.10` (`17/20`, `3.59e-4`) | `4.42` (`17/20`, `3.24e-5`) | `0.897` |
| `MT` | `18.84` | `5.83` (`20/20`, `1.91e-6`) | `-0.53` | `+6.37` (`19/20`, `1.14e-5`) | `5.12` (`19/20`, `5.72e-6`) | `0.877` |
| `TEO` | `18.61` | `5.57` (`20/20`, `1.91e-6`) | `-0.26` | `+5.83` (`17/20`, `7.82e-5`) | `5.11` (`18/20`, `9.54e-6`) | `0.917` |
| `TE` | `18.07` | `5.79` (`20/20`, `1.91e-6`) | `-0.13` | `+5.92` (`19/20`, `1.72e-5`) | `5.27` (`19/20`, `9.54e-6`) | `0.910` |
| `LIP` | `17.72` | `5.34` (`20/20`, `1.91e-6`) | `-0.10` | `+5.44` (`16/20`, `7.63e-5`) | `4.98` (`18/20`, `2.29e-5`) | `0.933` |
| `7A` | `16.82` | `5.01` (`20/20`, `1.91e-6`) | `-0.08` | `+5.08` (`17/20`, `4.58e-5`) | `4.57` (`18/20`, `2.48e-5`) | `0.912` |
| `FEF` | `16.38` | `4.69` (`20/20`, `1.91e-6`) | `0.43` | `+4.26` (`16/20`, `3.49e-4`) | `4.48` (`17/20`, `7.63e-5`) | `0.956` |
| `PFC` | `15.61` | `4.27` (`18/20`, `7.63e-6`) | `0.14` | `+4.13` (`15/20`, `3.49e-4`) | `3.85` (`18/20`, `6.87e-5`) | `0.902` |

- **Fixation flash-cost diagnostic:** `fixation_delta` (`hab_full − no_flash_hab`) = `+0.0691` (`sd = 0.0326`, `p_sf = 1.91e-6`).
- **Ephaptic coupling diagnostic (`ER3-G5`, non-gating):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.0453` (`sd = 0.0429`, `p_sf = 3.17e-4`). Across all `10` areas, `f1_diff_hz` (`alpha = 0.02 − 0.0`) was negative: `-2.25` (`V1`) to `-3.36 Hz` (`V4`), `p_sf = 1.68e-4..1.13e-2` (all areas negative; informational note alongside `ER3-G5`).
- **Receipt provenance label note:** `parent_commit` inside `techtree_extra_r3_lthab_v3.json` records `c40f15c1` (`v2` seal); the exact pre-exec freeze commit is `560ae792e0f986357b44c872139b2653a0599d58`.

---

## 3. Mechanistic Findings & Boundary

1. **Delayed-loop damping completes 10-area `Extra R3` out-of-sample:** On the fresh unseen cohort `[17331..17350]`, `r1.motor_gain = 0.20` (continuing `0.45 → 0.35 → 0.30 → 0.25 → 0.20`) eliminated every abort across all `120` main trials (`0/120`, `pref1_max_abs = 0.0`) and all `6` `dt = 0.05 ms` trials (`0/6`), with clean habituation (`4.27–5.83 Hz`, `p_sf ≤ 7.63e-6`), flat `C0` (`-0.65..+0.43 Hz`), `+4.13..+6.37 Hz` `Full − C0` (`p_sf ≤ 3.59e-4`), and textbook spontaneous recovery (`3.55–5.27 Hz`, `82.5–95.6%` of `h_drop`, `p_sf ≤ 7.63e-5`) across all `10` areas.
2. **Scope & trade-off boundary:** Preserves `Extra R3 v1` (`6b7c44ec`) and `Extra R3 v2` (`c40f15c1`) `PARTIAL_NEGATIVE` receipts immutably. `Extra R1 v2` (`7f4cb6d5`) and `Extra R2 v1` (`3950cd95`) remain sealed verbatim at `motor_gain = 0.45`. Joint single-parameter qualification across `R1–R8` belongs to post-`32/32` unified consolidation.

---

## 4. Visualizations

- `V0`: [`figures/extra_r3_v3_v0_schematic.png`](figures/extra_r3_v3_v0_schematic.png)
- `V1`: [`figures/extra_r3_v3_v1_spont_raster.png`](figures/extra_r3_v3_v1_spont_raster.png) *(note: cosmetic title prefix reads `Extra R3 V1` from shared helper; `seed=17331`)*
- `V2`: [`figures/extra_r3_v3_v2_closed_loop.png`](figures/extra_r3_v3_v2_closed_loop.png) *(note: cosmetic title prefix reads `Extra R3 V2`; `seed=17331, mg=0.20`)*
- `V3`: [`figures/extra_r3_v3_v3_atlas.png`](figures/extra_r3_v3_v3_atlas.png) *(titled `passed = True, kp=320, r_set=14.0 Hz, fl=250 pA, mg=0.20, seeds = 17331..17350, n=20`; all 3 panels crisp, zero overlap/clipping, every area's `95% z=1.96 CI` clears `1.0 Hz`)*

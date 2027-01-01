# Synthesis: Tier 4 `Extra` — Rung 3 `v1` (`fixation longterm habituation`, 10 Areas, `N = 450`, `n = 20`) — `PARTIAL_NEGATIVE`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`4/6` top-level gates / `6/9` gate keys `PASS`**; **`0/80` aborts in sSTD and `α=0` arms**, **`2/40` aborts in `C0` arms** [`ER3-G1` FAIL], **all `10/10` areas pass `ER3-G4a` and `ER3-G4b`**, **`9/10` areas pass `ER3-G4c`** with only `PFC` `rec_p_sf = 0.052887 > 0.05` despite `rec = +1.83 Hz`)  
**Pre-exec freeze SHA:** `b42bc9cad0e93a1be70767cbf766efe3a0b853d4`  
**Parent seals:** `Extra R1 v1` (`76a1d59e`, `PARTIAL_NEGATIVE` preserved) · `Extra R1 v2` (`7f4cb6d5`, `QUALIFIED`) · `Extra R2 v1` (`3950cd95`, `QUALIFIED`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r3_lthab_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r3_lthab_v1.json) (`elapsed_s = 969.63 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R3_DEV_SEEDS_20 = [17141..17160]` (`dt = 0.05 ms` on `[17141..17143]`; locked confirmatory `[17127..17134]` untouched)  
**Configuration:** `EXTRA_R3_PARAMS = LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.30), flash_pA=250.0)`, `u_dep = 1.20`, `r_set_hz = 14.0`, `x_min = 0.45`, `120 ms` window, `EXTRA_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "MT": 1, "TEO": 2, "TE": 2, "LIP": 3, "7A": 3, "FEF": 4, "PFC": 4}`.  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER3-G1..ER3-G6`, All 9 Keys, Strictly Unrelaxed)

| Gate | Result | Evidence |
|---|---|---|
| `ER3-G1_frozen_parity_and_pref1_zero` | **`FAIL`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, `hab/c0/alpha0_minus_no_max_abs_hz = 0.0`, **but `total_aborts = 2`** (`hab_full=0`, `no_flash_hab=0`, `c0_fast_only=1`, `no_flash_c0=1`, `hab_full_alpha000=0`, `no_flash_alpha000=0`) |
| `ER3-G2_admissibility_x_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, `max_cell_rate_hz = 12.54 Hz`, `x_syn ∈ [0.45, 1.0]` (`C0` pinned at `1.0`), mean `E = 4.44–5.09 Hz`, mean `PV = 7.60–9.47 Hz`, `NoFlash` E stationarity `+0.038..+0.085 Hz`, PV `-0.220..+0.074 Hz` |
| `ER3-G3_continuous_16s_fixation` | **`PASS`** | `hab_full`: `20/20` completed (`100%`), `mean_active_error = 0.2049` (`[0.1413, 0.3069]`); all `6` arms `20/20` (`err = 0.1257–0.2049`) |
| `ER3-G4_habituation_falsifier_recovery` | **`FAIL`** | Composite gate (`ER3-G4a and ER3-G4b and ER3-G4c`): `False` (sole failure: `ER3-G4c` `PFC`) |
| `ER3-G4a_habituation_depth` | **`PASS`** | **ALL `10/10` areas pass:** `F1 = 15.19–20.20 Hz` (`> 5.0`), `h_drop = 3.78–5.63 Hz` (`> 2.0`), `n_pos = 19–20/20` (`>= 18/20`), `p_sf ≤ 3.81e-6` |
| `ER3-G4b_falsifier_separation` | **`PASS`** | **ALL `10/10` areas pass:** `Full − C0 = +2.47..+5.68 Hz` (`> 1.5`), `n_pos = 14–19/20`, `p_sf ≤ 0.0148` |
| `ER3-G4c_spontaneous_recovery` | **`FAIL`** | `9/10` areas pass (`rec_hz = 2.67–4.07 Hz`, `n_pos = 14–19/20`, `p_sf = 7.63e-6..0.00535`); **only `PFC` fails `p_sf < 0.05`: `rec_hz = +1.83 Hz`, `n_pos = 14/20`, `p_sf = 0.052887`** |
| `ER3-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17141..17143]`): `6/6` completed, **`0/6` aborts**, finite, all `10` areas `h_drop = 3.05–4.48 Hz` & `rec = 1.50–4.94 Hz` (`PFC rec = +2.55 Hz`); repeat `max_rel_diff = 0.0` |
| `ER3-G6_visualizations_generated` | **`PASS`** | All `4` relative-path 10-area `V0–V3` figures saved and visually inspected (`passed = False` in `V3` suptitle; crisp, distinct Tol wine `#882255` for `TE`, zero overlap/clipping) |

*H3 arithmetic reconciliation:* Top-level gates `ER3-G1..G6` = **`4/6` PASS** (`G2, G3, G5, G6`). All `9` gate keys = **`6/9` PASS** (`G2, G3, G4a, G4b, G5, G6`). `sum(per_arm_aborts.values()) = 0+0+1+1+0+0 = 2 == total_aborts` (`n_aborted` counts transient excursion/re-acquisition resets within a trial; all `120` trials still reached `completed = True` with `psth_complete = True`). `sum(arms.*.n_completed) = 120/120`, `sum(arms.*.n_aborted) = 2`.

---

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (`n_pos`, `p_sf`) | `rec / h_drop` |
|---|---:|---|---:|---|---|---:|
| `V1` | `20.20` | `3.78` (`19/20`, `3.81e-6`) | `1.32` | `+2.47` (`14/20`, `1.48e-2`) | `2.71` (`17/20`, `4.88e-4`) | `0.716` |
| `V2` | `19.17` | `4.54` (`20/20`, `1.91e-6`) | `0.79` | `+3.74` (`15/20`, `5.91e-4`) | `3.34` (`16/20`, `5.89e-4`) | `0.737` |
| `V4` | `18.82` | `4.11` (`20/20`, `1.91e-6`) | `1.03` | `+3.08` (`15/20`, `7.19e-3`) | `2.72` (`14/20`, `3.52e-3`) | `0.662` |
| `MT` | `18.83` | `5.54` (`20/20`, `1.91e-6`) | `0.32` | `+5.23` (`19/20`, `2.10e-5`) | `4.07` (`18/20`, `7.63e-6`) | `0.735` |
| `TEO` | `18.51` | `4.79` (`19/20`, `3.81e-6`) | `0.76` | `+4.03` (`16/20`, `1.47e-3`) | `3.66` (`19/20`, `1.53e-5`) | `0.763` |
| `TE` | `17.91` | `5.625` (`20/20`, `1.91e-6`) | `-0.05` | `+5.68` (`19/20`, `3.81e-6`) | `3.88` (`18/20`, `7.06e-5`) | `0.689` |
| `LIP` | `17.82` | `5.17` (`19/20`, `3.81e-6`) | `0.06` | `+5.10` (`18/20`, `4.39e-5`) | `3.95` (`18/20`, `1.34e-5`) | `0.765` |
| `7A` | `16.55` | `4.78` (`20/20`, `1.91e-6`) | `0.14` | `+4.64` (`17/20`, `4.20e-5`) | `2.67` (`15/20`, `5.35e-3`) | `0.559` |
| `FEF` | `16.82` | `4.99` (`19/20`, `3.81e-6`) | `-0.06` | `+5.05` (`18/20`, `2.86e-5`) | `3.41` (`17/20`, `2.10e-4`) | `0.684` |
| **`PFC`** | `15.19` | `3.79` (`20/20`, `1.91e-6`) | `0.53` | `+3.26` (`16/20`, `1.05e-3`) | **`1.83` (`14/20`, `5.29e-2`)** | `0.484` |

- **Fixation flash-cost diagnostic:** `fixation_delta` (`hab_full − no_flash_hab`) = `+0.0651` (`sd = 0.0372`, `p_sf = 1.91e-6`).
- **Ephaptic coupling diagnostic (`ER3-G5`):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.0463` (`sd = 0.0433`, `p_sf = 4.96e-5`).

---

## 3. Mechanistic Diagnostics & Next Step (`Extra R3 v2`)

1. **`C0`-only aborts require an `r1` delayed-loop change, not an `sSTD` change:** All `4` `sSTD`-enabled arms (`hab_full`, `no_flash_hab`, `hab_full_alpha000`, `no_flash_alpha000`) achieved **`0/80` aborts** (`pref1_max_abs = 0.0`). Both aborts occurred exclusively in `u_dep = 0.0` arms (`c0_fast_only = 1`, `no_flash_c0 = 1`). Any edit invariant at `u_dep = 0` cannot fix `ER3-G1`; therefore `v2` must test a single principal `r1` delayed-loop damping/gain delta.
2. **`PFC` spontaneous recovery variance:** `PFC` recovered positively (`+1.83 Hz`, `48.4%` of `h_drop`, `14/20` positive), but wide across-seed variance (`sd = 3.96 Hz`, `95% z=1.96 CI [+0.10, +3.57] Hz`, `min = -5.21 Hz`, `max = +10.42 Hz`) pushed exact two-sided `p_sf` to `0.052887` (while the normal-approx CI narrowly excludes `0`). By contrast, `hab_full_alpha000` (`α = 0.0`) reached `PFC rec = +3.19 Hz` (`97.2%`, `18/20`, `p_sf = 9.73e-5`), and `dt = 0.05 ms` (`[17141..17143]`) achieved `6/6` `0` aborts with `PFC rec = +2.55 Hz`.
3. **Note on `C0` `PFC` recovery:** Even in `C0` (`u_dep = 0`), `PFC` showed `rec_hz = +1.81 Hz` (`p_sf = 0.00580`, `h_drop = +0.53 Hz`), consistent with slow operating-point drift across the `16 s` trial; `ER3-G4b` (`Full − C0`) already isolates depression-specific `h_drop` (`+3.26 Hz`, `p_sf = 1.05e-3`).
4. **Next action:** Preserve this `v1` receipt and its `V0–V3` figures immutably. Run a two-stage spent-seed diagnostic on `[17141..17160]` (zero fresh seeds touched) comparing three single `r1` deltas (`motor_gain = 0.25`, `kd_sens_pA = 70.0`, `kp_sens_pA = 260.0`), then freeze `Extra R3 v2` on fresh disjoint seeds `[17311..17330]`.

---

## 4. Visualizations

- `V0`: [`figures/extra_r3_v0_schematic.png`](figures/extra_r3_v0_schematic.png)
- `V1`: [`figures/extra_r3_v1_spont_raster.png`](figures/extra_r3_v1_spont_raster.png)
- `V2`: [`figures/extra_r3_v2_closed_loop.png`](figures/extra_r3_v2_closed_loop.png)
- `V3`: [`figures/extra_r3_v3_atlas.png`](figures/extra_r3_v3_atlas.png) *(titled `passed = False, kp=320, r_set=14.0 Hz, fl=250 pA, mg=0.30, seeds = 17141..17160, n=20`; all 3 panels crisp, zero clipping/overlap, distinct Tol wine `#882255` for `TE`)*

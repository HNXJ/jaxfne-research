# Synthesis: Tier 3 `Large` — Rung 3 `v6` (`fixation longterm habituation`, `r1.motor_gain = 0.30`, `flash_pA = 250.0 pA`, `n = 20`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (**`6/6` top-level gates / `9/9` gate keys `PASS`**; **`0/120` aborts across all `6` arms**, **`20/20` positive `h_drop` in all `7` areas [`p_sf = 1.91e-6`]**, **`Full − C0 = +3.63..+5.41 Hz` [`p_sf ≤ 8.51e-4`]**, **`rec_hz = 4.77–5.80 Hz` [`18–20/20`, `p_sf ≤ 1.53e-5`]**, `dt = 0.05 ms` `6/6` `0` aborts, repeat `max_rel_diff = 0.0`)  
**Pre-exec freeze SHA:** `7991c83e` (`origin/dev`, critic `c23e64dc` `ACCEPT_WITH_NOTES 94/100`, all 3 P2 wording notes resolved before freeze)  
**Parent seals:** `Large R3 v1` (`7cc18186`, `5/6` / `7/9`) · `v2` (`3175ef82`, `4/6` / `5/9`) · `v3` (`e2981308`, `4/6` / `4/9`) · `v4` (`2cdc515a`, `5/6` / `7/9`, `0/120` aborts) · `v5` (`b7e0779a`, `4/6` / `6/9`, `2` `hab_full` aborts)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r3_lthab_v6.json`](../../../works/fixation-oglo/data/techtree_large_r3_lthab_v6.json) (`elapsed_s = 457.69 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R3_V6_DEV_SEEDS_20 = [16341..16360]` (`dt=0.05 ms` on `[16341..16343]`; locked confirmatory `[16127..16134]` untouched)  
**Single principal delta vs `v5` (`b7e0779a`):** **`r1.motor_gain: 0.35 -> 0.30`** (`flash_pA = 250.0 pA`, `u_dep = 1.20`, `tau_rec_s = 4.5`, `r_set_hz = 14.0`, `x_min = 0.45`, `120 ms` window, `LARGE_R3_AREA_LAG_STEPS`, and all `9` gate thresholds strictly unchanged).  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR3-G1..LR3-G6`, All 9 Keys, Strictly Unrelaxed)

| Gate | Result | Evidence |
|---|---|---|
| `LR3-G1_frozen_parity_and_pref1_zero` | **`PASS`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, **`total_aborts = 0`** (`per_arm_aborts`: all `6` arms `= 0`), `hab/c0/alpha0_minus_no_max_abs_hz = 0.0` |
| `LR3-G2_admissibility_x_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, `max_cell_rate_hz = 12.84 Hz`, `x_syn ∈ [0.45, 1.0]` (`C0` pinned at `1.0`), `NoFlash` E stationarity mean shift `-0.099..-0.044 Hz`, PV `-0.161..-0.002 Hz` |
| `LR3-G3_continuous_16s_fixation` | **`PASS`** | `hab_full`: `20/20` completed (`100%`), `mean_active_error = 0.2816` (`< 0.50`); all `6` arms `20/20` (`err = 0.1411–0.2816`) |
| `LR3-G4_habituation_falsifier_recovery` | **`PASS`** | Composite gate (`LR3-G4a and LR3-G4b and LR3-G4c`): `True` |
| `LR3-G4a_habituation_depth` | **`PASS`** | **ALL `7/7` areas pass:** `F1 = 16.92–19.80 Hz` (`> 5.0`), `h_drop = 3.95–5.02 Hz` (`> 2.0`), **`n_pos = 20/20`** (`>= 18/20`), `p_sf = 1.91e-6` |
| `LR3-G4b_falsifier_separation` | **`PASS`** | **ALL `7/7` areas pass:** `Full − C0 = +3.63..+5.41 Hz` (`> 1.5`), `n_pos = 16–19/20`, `p_sf ≤ 8.51e-4` |
| `LR3-G4c_spontaneous_recovery` | **`PASS`** | **ALL `7/7` areas pass:** `rec_hz = 4.77–5.80 Hz` (`> 1.0`), `n_pos = 18–20/20`, `p_sf ≤ 1.53e-5` (`recovery_fraction = 1.09–1.24`, see §3) |
| `LR3-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt=0.05 ms` (`[16341..16343]`): `6/6` completed, `0/6` aborts, finite, all `7` areas `h_drop = 5.90–7.56 Hz` & `rec = 4.98–7.60 Hz`; repeat `max_rel_diff = 0.0` |
| `LR3-G6_visualizations_generated` | **`PASS`** | All `4` relative-path 7-area `V0–V3` figures saved and visually inspected (`passed = True, r_set=14.0 Hz, fl=250 pA, mg=0.30` in `V3` suptitle; zero clipping/overlap) |

*H3 count reconciliation:* Top-level gates `LR3-G1..G6` = **`6/6` PASS**. All `9` gate keys = **`9/9` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `sum(arms.*.n_completed) = 120/120`, `sum(arms.*.n_aborted) = 0`.

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (`n_pos`, `p_sf`) | `rec / h_drop` |
|---|---:|---|---:|---|---|---:|
| `V1` | `19.80` | `3.95` (`20/20`, `1.91e-6`) | `0.31` | `+3.63` (`16/20`, `5.95e-4`) | `4.77` (`20/20`, `1.91e-6`) | `1.21` |
| `V2` | `19.16` | `4.59` (`20/20`, `1.91e-6`) | `-0.19` | `+4.78` (`18/20`, `1.70e-4`) | `5.17` (`19/20`, `5.72e-6`) | `1.13` |
| `V4` | `18.29` | `4.13` (`20/20`, `1.91e-6`) | `0.20` | `+3.92` (`16/20`, `8.51e-4`) | `5.11` (`18/20`, `1.14e-5`) | `1.24` |
| `TEO` | `18.52` | `5.02` (`20/20`, `1.91e-6`) | `-0.39` | `+5.41` (`18/20`, `2.29e-5`) | `5.80` (`19/20`, `3.81e-6`) | `1.15` |
| `LIP` | `17.84` | `4.40` (`20/20`, `1.91e-6`) | `0.05` | `+4.35` (`17/20`, `1.11e-4`) | `5.32` (`19/20`, `5.72e-6`) | `1.21` |
| `FEF` | `17.74` | `4.90` (`20/20`, `1.91e-6`) | `-0.11` | `+5.01` (`18/20`, `3.62e-5`) | `5.31` (`18/20`, `1.53e-5`) | `1.09` |
| `PFC` | `16.92` | `4.21` (`20/20`, `1.91e-6`) | `-0.25` | `+4.47` (`19/20`, `2.86e-5`) | `4.98` (`19/20`, `3.81e-6`) | `1.18` |

- **Fixation flash-cost diagnostic:** `fixation_delta` (`hab_full − no_flash_hab`) = `+0.0940` (`p_sf = 1.91e-6`).
- **Ephaptic coupling diagnostic (`LR3-G5`):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.0948` (`sd = 0.0701`, `p_sf = 1.91e-5`).
- **Explicit `1.0 s` `Large R1` initial-slew trade-off:** On `Large R1` (`[16101..16110]`), `motor_gain = 0.30` completed `10/10` (`all_finite = True`, `max_cell_rate_hz = 15.179 Hz`) with `mean_active_error = 0.5151` (exceeding `LR1-G3 < 0.50`, vs `0.5026` at `0.35` and `0.4938` at `0.45`). `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`.

## 3. Mechanistic Findings & Boundary

1. **Delayed-loop damping + contrast pairing resolves both `Large R3` failure modes out-of-sample:** On the fresh unseen cohort `[16341..16360]`, lowering `r1.motor_gain: 0.35 -> 0.30` alongside `flash_pA = 250.0 pA` eliminated every abort across all `120` `dt=0.1 ms` trials (`0/120`, `pref1_max_abs = 0.0 Hz`) and all `6` `dt=0.05 ms` trials (`0/6`), while yielding `20/20` positive `h_drop` in every area (`p_sf = 1.91e-6`), flat `C0` (`-0.39..+0.31 Hz`), `+3.63..+5.41 Hz` `Full − C0`, and `4.77–5.80 Hz` spontaneous recovery.
2. **Observed `F_rec` slight overshoot (`recovery_fraction = 1.09–1.24`):** Evoked `Δr` at `F_rec` slightly exceeded `F1` across all `7` areas (visible in `V3` Panel A, alongside late-sequence `F4 -> F5 -> F6` upward drift in `V4, TEO, LIP, FEF`, an `F5` dip in `V1`/`V2`, and a slight `F6` dip after `F5` rise in `PFC`). Because `V3` Panel A plots raw evoked `Δr` after `u_dep = 1.20` depression, this note records the observed `recovery_fraction > 1.0` without assigning an unverified causal label.
3. **Mechanistic Scope & Boundary:** Qualifies continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `r1.motor_gain = 0.30`, `flash_pA = 250.0 pA`). Preserves `Large R3 v1` (`7cc18186`), `v2` (`3175ef82`), `v3` (`e2981308`), `v4` (`2cdc515a`), and `v5` (`b7e0779a`) `PARTIAL_NEGATIVE` receipts immutably. Does not retroactively modify `Large R1`/`R2`, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r3_v6_v0_schematic.png`](figures/large_r3_v6_v0_schematic.png)
- `V1`: [`figures/large_r3_v6_v1_spont_raster.png`](figures/large_r3_v6_v1_spont_raster.png)
- `V2`: [`figures/large_r3_v6_v2_closed_loop.png`](figures/large_r3_v6_v2_closed_loop.png)
- `V3`: [`figures/large_r3_v6_v3_atlas.png`](figures/large_r3_v6_v3_atlas.png) *(titled `passed = True, r_set=14.0 Hz, fl=250 pA, mg=0.30, seeds = 16341..16360, n=20`; all 3 panels crisp, zero clipping/overlap)*

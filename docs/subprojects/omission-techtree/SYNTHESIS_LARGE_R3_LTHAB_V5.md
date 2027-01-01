# Synthesis: Tier 3 `Large` — Rung 3 `v5` (`fixation longterm habituation`, `flash_pA = 250.0 pA`, `n = 20`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`4/6` top-level gates / `6/9` gate keys PASS; `3/9` `False`** — `LR3-G2`, `LR3-G3` [`18/20`, `err = 0.2960`], **`LR3-G4a` [`19–20/20` positive `h_drop` in ALL `7` areas, `p_sf ≤ 7.63e-6`]**, **`LR3-G4b` [`+3.64..+5.55 Hz`, `p_sf ≤ 0.001120`]**, `LR3-G5`, and `LR3-G6` ALL `PASS`; solely `2` aborted `hab_full` seeds [`16327`, `16339`] failed `LR3-G1` [`total_aborts = 2`, `all_psth_complete = False`, `hab_minus_no_max_abs_hz = 2.50 Hz`] and left `F_rec = NaN` in `LR3-G4c` / composite `LR3-G4`; receipt preserved immutably without threshold relaxation or seed exclusion)  
**Pre-exec freeze SHA:** `cc7c5c7f` (`origin/dev`, critic `2fc36446` `ACCEPT 96/100`)  
**Parent seals:** `Large R3 v1` (`7cc18186`, `5/6` / `7/9`) · `v2` (`3175ef82`, `4/6` / `5/9`) · `v3` (`e2981308`, `4/6` / `4/9`) · `v4` (`2cdc515a`, `5/6` / `7/9`, `0/120` aborts)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r3_lthab_v5.json`](../../../works/fixation-oglo/data/techtree_large_r3_lthab_v5.json) (`elapsed_s = 454.44 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R3_V5_DEV_SEEDS_20 = [16321..16340]` (`dt=0.05 ms` on `[16321..16323]`; locked confirmatory `[16127..16134]` untouched)  
**Single principal delta vs `v4` (`2cdc515a`):** **`flash_pA: 180.0 -> 250.0 pA`** (`r1.motor_gain = 0.35`, `u_dep = 1.20`, `tau_rec_s = 4.5`, `r_set_hz = 14.0`, `x_min = 0.45`, `120 ms` window, `LARGE_R3_AREA_LAG_STEPS`, and all `9` gate thresholds strictly unchanged).  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR3-G1..LR3-G6`, All 9 Keys, Strictly Unrelaxed)

| Gate | Result | Evidence |
|---|---|---|
| `LR3-G1_frozen_parity_and_pref1_zero` | **`FAIL`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, **but `all_psth_complete = False`, `total_aborts = 2` (`per_arm_aborts`: `hab_full=2, no_flash_hab=0, c0_fast_only=0, no_flash_c0=0, hab_full_alpha000=0, no_flash_alpha000=0`), `hab_minus_no_max_abs_hz = 2.50 Hz`** (seeds `16327` and `16339` aborted in `hab_full` and timed out at `1150` steps / `23.0 s`; per-seed `pre_vals` not serialized) |
| `LR3-G2_admissibility_x_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, `max_cell_rate_hz = 12.48 Hz`, `x_syn ∈ [0.45, 1.0]`, E stationarity mean shift `+0.05..+0.09 Hz`, PV `-0.14..+0.05 Hz` |
| `LR3-G3_continuous_16s_fixation` | **`PASS`** | `hab_full`: `18/20` completed (`90% >= 90%`), `mean_active_error = 0.2960` (`< 0.50`) |
| `LR3-G4_habituation_falsifier_recovery` | **`FAIL`** | Composite gate (`LR3-G4a and LR3-G4b and LR3-G4c`); fails solely via `LR3-G4c` (`NaN`) |
| `LR3-G4a_habituation_depth` | **`PASS`** | **ALL `7/7` areas pass!** `F1 = 17.08–19.81 Hz`, `h_drop = 3.69–5.25 Hz`, **`n_pos = 19–20/20`**, `p_sf ≤ 7.63e-6` |
| `LR3-G4b_falsifier_separation` | **`PASS`** | **ALL `7/7` areas pass!** `Full − C0 = +3.64..+5.55 Hz`, `p_sf ≤ 0.001120` |
| `LR3-G4c_spontaneous_recovery` | **`FAIL`** | All `7` areas `rec_hz = NaN`, `rec_p_sf = NaN` (tainted by incomplete seeds `16327` and `16339`, which never reached `F_rec`; `rec_n_pos = 15–18/20` raw JSON, i.e., **`15–18/18` complete seeds** since `NaN > 0.0` evaluates `False`) |
| `LR3-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt=0.05 ms` (`[16321..16323]`): `6/6` completed, `0/6` aborts, finite, all `7` areas `h_drop > 0` (`1.23–2.85 Hz`) & `rec > 0` (`1.16–3.59 Hz`); repeat `max_rel_diff = 0.0` |
| `LR3-G6_visualizations_generated` | **`PASS`** | All `4` relative-path 7-area `V0–V3` figures saved (`passed = False, r_set=14.0 Hz, fl=250 pA, mg=0.35` in `V3` suptitle; Panel C blank due to `NaN` `rec_hz`) |

*H3 count reconciliation:* Top-level gates `LR3-G1..G6` = **`4/6` PASS** (`G2, G3, G5, G6`), `2/6` FAIL (`G1, G4`). All `9` gate keys = **`6/9` PASS**, `3/9` FAIL (`G1, G4, G4c`). `sum(per_arm_aborts.values()) = 2 + 0 + 0 + 0 + 0 + 0 = 2 == total_aborts`.

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (`rec_n_pos` / 18 complete, `p_sf`) |
|---|---:|---|---:|---|---|
| `V1` | `19.81` | `3.69` (`19/20`, `3.81e-6`) | `0.05` | `+3.64` (`18/20`, `8.54e-4`) | `NaN` (`15/18`, `NaN`) |
| `V2` | `19.11` | `4.21` (`20/20`, `1.91e-6`) | `-0.05` | `+4.26` (`17/20`, `7.50e-4`) | `NaN` (`16/18`, `NaN`) |
| `V4` | `18.32` | `3.88` (`19/20`, `7.63e-6`) | `-0.03` | `+3.91` (`17/20`, `0.001120`) | `NaN` (`16/18`, `NaN`) |
| `TEO` | `18.50` | `5.11` (`20/20`, `1.91e-6`) | `-0.28` | `+5.39` (`18/20`, `2.86e-5`) | `NaN` (`16/18`, `NaN`) |
| `LIP` | `18.03` | `4.72` (`19/20`, `3.81e-6`) | `0.05` | `+4.66` (`17/20`, `6.48e-5`) | `NaN` (`18/18`, `NaN`) |
| `FEF` | `17.42` | `5.25` (`20/20`, `1.91e-6`) | `-0.30` | `+5.55` (`18/20`, `2.10e-5`) | `NaN` (`17/18`, `NaN`) |
| `PFC` | `17.08` | `4.96` (`19/20`, `3.81e-6`) | `-0.19` | `+5.15` (`19/20`, `2.67e-5`) | `NaN` (`18/18`, `NaN`) |

- **Ephaptic coupling diagnostic (`LR3-G5`):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.1169` (`sd = 0.0815`, `p_sf = 1.53e-5`).
- **Preserved `v4` `1.0 s` `Large R1` initial-slew trade-off:** `motor_gain = 0.35` completed `10/10` on `Large R1` (`[16101..16110]`) with `mean_active_error = 0.5026` (exceeding `LR1-G3 < 0.50`, vs `0.4938` at `0.45`). `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`.

## 3. Diagnostic Findings & Mechanistic Scope

1. **Both `LR3-G4a` and `LR3-G4b` cleanly solved out-of-sample:** Raising `flash_pA: 180.0 -> 250.0 pA` on fresh unseen seeds `[16321..16340]` delivered `19–20/20` positive `h_drop` in ALL `7` areas (`3.69–5.25 Hz`, `p_sf ≤ 7.63e-6`), dead-flat `C0` (`-0.30..+0.05 Hz`), and `+3.64..+5.55 Hz` `Full − C0` (`p_sf ≤ 0.001120`), with `0` aborts in all `5` other arms (`no_flash_hab`, `c0_fast_only`, `no_flash_c0`, `hab_full_alpha000`, `no_flash_alpha000`).
2. **Remaining failure localized cleanly to `hab_full` flash-evoked gaze kicks:** Seeds `16327` (`err = 0.4479`, `final_radius = 0.2493`) and `16339` (`err = 0.3721`, `final_radius = 0.2237`) each aborted once in `hab_full` and timed out at `1150` steps (`23.0 s`), preventing completion of `F_rec`. Zero `C0`/`NoFlash`/`alpha=0` aborts occurred (`0/100`), consistent with stronger `250 pA` flash transients perturbing the `mg = 0.35` gaze controller slightly past `r = 1.0`.
3. **Mechanistic Scope & Boundary:** Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `r1.motor_gain = 0.35`, `flash_pA = 250.0 pA`). Preserves `v1`–`v5` receipts immutably. Note that `LR3-G4c` is `NaN`-tainted by incomplete seeds `16327` and `16339` (`15–18/18` complete seeds recovered positively). Does not retroactively modify `Large R1`/`R2`, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r3_v5_v0_schematic.png`](figures/large_r3_v5_v0_schematic.png)
- `V1`: [`figures/large_r3_v5_v1_spont_raster.png`](figures/large_r3_v5_v1_spont_raster.png)
- `V2`: [`figures/large_r3_v5_v2_closed_loop.png`](figures/large_r3_v5_v2_closed_loop.png)
- `V3`: [`figures/large_r3_v5_v3_atlas.png`](figures/large_r3_v5_v3_atlas.png) *(honestly titled `passed = False, r_set=14.0 Hz, fl=250 pA, mg=0.35`; Panel C blank because `rec_hz = NaN`)*

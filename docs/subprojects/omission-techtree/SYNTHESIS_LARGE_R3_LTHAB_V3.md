# Synthesis: Tier 3 `Large` — Rung 3 `v3` (`fixation longterm habituation`, `r_set_hz = 11.5 Hz`, `n = 20`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`4/6` top-level gates / `4/9` gate keys PASS; `5/9` `False`** — `LR3-G1` failed on `total_aborts = 3`, `all_psth_complete = False`, and `hab_minus_no_max_abs_hz = 4.17 Hz` via seed `16185` aborting in `hab_full`; `LR3-G4` composite failed across `LR3-G4a`, `LR3-G4b`, and `LR3-G4c` [all `rec_hz = NaN` due to incomplete seed `16185`]; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `a813f8a7` (`origin/dev`, critic `27a29b12` `ACCEPT 96/100`)  
**Parent seals:** `Large R3 v1` `PARTIAL_NEGATIVE` (`7cc18186`, `5/6` top-level / `7/9` keys PASS, critic `ACCEPT 99/100`) · `Large R3 v2` `PARTIAL_NEGATIVE` (`3175ef82`, `4/6` top-level / `5/9` keys PASS, critic `ACCEPT 96/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r3_lthab_v3.json`](../../../works/fixation-oglo/data/techtree_large_r3_lthab_v3.json) (`elapsed_s = 522.01 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R3_V3_DEV_SEEDS_20 = [16181..16200]` (`dt=0.05 ms` on `[16181..16183]`; locked confirmatory `[16127..16134]` untouched)  
**Single principal delta vs `v2`:** **`r_set_hz: 14.0 -> 11.5 Hz`** (`u_dep = 1.20`, `120 ms` window, `LARGE_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`, and all `9` gate thresholds strictly unchanged).  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR3-G1..LR3-G6`, All 9 Keys, Strictly Proportional `18/20` Rule)

| Gate | Result | Evidence |
|---|---|---|
| `LR3-G1_frozen_parity_and_pref1_zero` | **`FAIL`** | `alpha=0` & `wscale=1` parity `True`, `eph_cross_area_edges = 0`, **but `all_psth_complete = False`, `total_aborts = 3` (`per_arm_aborts`: `hab_full=1, no_flash_hab=0, c0_fast_only=1, no_flash_c0=1, hab_full_alpha000=0, no_flash_alpha000=0`), `hab_minus_no_max_abs_hz = 4.17 Hz`** (inferred from sole incomplete/aborted `hab_full` seed `16185`, which timed out at `1150` steps / `23.0 s`; per-seed `pre_vals` not serialized) |
| `LR3-G2_admissibility_x_bounds_and_stationarity` | `PASS` | `all_finite = True`, `max_cell_rate_hz = 12.38 Hz`, `x_syn ∈ [0.45, 1.0]`, E stationarity mean shift `-0.07..-0.03 Hz` (`\|·\| < 1.5 Hz`) |
| `LR3-G3_continuous_16s_fixation` | `PASS` | `hab_full`: `19/20` completed (`95% >= 90%`), `mean_active_error = 0.2833` (`< 0.50`) |
| `LR3-G4_habituation_falsifier_recovery` | **`FAIL`** | Composite gate (`LR3-G4a and LR3-G4b and LR3-G4c`); all 3 subgates `False` |
| `LR3-G4a_habituation_depth` | **`FAIL`** | All 7 areas clear `F1 > 5.0` (`12.36–16.30 Hz`), `h_drop > 2.0` (`2.25–4.20 Hz`), and `p_sf ≤ 0.000740`, **but `TEO` (`16/20`) and `FEF` (`16/20`) miss proportional `>= 18/20`** |
| `LR3-G4b_falsifier_separation` | **`FAIL`** | `V1, V2, V4, LIP` pass (`+2.14..+3.43 Hz`, `p_sf ≤ 0.046690`); **`TEO` (`+2.09 Hz, p_sf = 0.054161`), `FEF` (`+1.50 Hz, p_sf = 0.142570`), and `PFC` (`+1.48 Hz, p_sf = 0.175879`) fail** |
| `LR3-G4c_spontaneous_recovery` | **`FAIL`** | All 7 areas `rec_hz = NaN`, `rec_p_sf = NaN` (contaminated by incomplete seed `16185`, which never reached `F_rec`; `rec_n_pos` = `15–17/20` raw JSON, i.e., `15–17/19` complete seeds since `NaN > 0.0` evaluates `False`) |
| `LR3-G5_ephaptic_dt_and_determinism` | `PASS` | `dt=0.05 ms` (`[16181..16183]`): completed, finite, all 7 areas `h_drop > 0` (`3.09–5.09 Hz`) & `rec > 0` (`0.69–3.28 Hz`); repeat `max_rel_diff = 0.0` |
| `LR3-G6_visualizations_generated` | `PASS` | All 4 relative-path 7-area `V0–V3` figures saved (`passed = False`, `r_set=11.5 Hz` in `V3` suptitle; Panel C blank due to `NaN` `rec_hz`) |

*H3 count reconciliation:* Top-level gates `LR3-G1, G2, G3, G4, G5, G6` = **`4/6` PASS** (`G2, G3, G5, G6`), `2/6` FAIL (`G1, G4`). All 9 gate keys = **`4/9` PASS**, `5/9` FAIL (`G1, G4, G4a, G4b, G4c`). `sum(per_arm_aborts.values()) = 1 + 0 + 1 + 1 + 0 + 0 = 3 == total_aborts`.

## 2. Per-Area Habituation, `C0` Falsifier & Recovery (`n = 20`, Verbatim)

| Area | `F1` (Hz) | `h_drop` Full (Hz, `n_pos`, `p_sf`) | `h_drop` `C0` (Hz) | `Full − C0` (Hz, `n_pos`, `p_sf`) | `rec_hz` (`rec_n_pos`, `p_sf`) |
|---|---:|---|---:|---|---|
| `V1` | `16.30` | `4.18` (`20/20`, `1.91e-6`) | `0.75` | `+3.43` (`16/20`, `3.19e-4`) | `NaN` (`17/20`, `NaN`) |
| `V2` | `14.85` | `3.70` (`19/20`, `7.63e-6`) | `0.78` | `+2.92` (`14/20`, `0.004053`) | `NaN` (`17/20`, `NaN`) |
| `V4` | `14.99` | `4.20` (`20/20`, `1.91e-6`) | `1.19` | `+3.00` (`15/20`, `0.003290`) | `NaN` (`16/20`, `NaN`) |
| `TEO` | `13.39` | `2.73` (**`16/20`**, `2.40e-4`) | `0.64` | `+2.09` (`12/20`, **`0.054161`**) | `NaN` (`17/20`, `NaN`) |
| `LIP` | `13.87` | `3.27` (`19/20`, `3.62e-5`) | `1.13` | `+2.14` (`14/20`, `0.046690`) | `NaN` (`15/20`, `NaN`) |
| `FEF` | `12.36` | `2.25` (**`16/20`**, `7.40e-4`) | `0.74` | `+1.50` (`11/20`, **`0.142570`**) | `NaN` (`16/20`, `NaN`) |
| `PFC` | `12.75` | `2.63` (`18/20`, `2.96e-4`) | `1.16` | **`+1.48`** (`11/20`, **`0.175879`**) | `NaN` (`16/20`, `NaN`) |

- **Ephaptic coupling diagnostic (`LR3-G5`):** `active_err` (`hab_full − hab_full_alpha000`) = `+0.1007` (`sd = 0.0632`, `p_sf = 1.14e-5`), confirming the modest adverse ephaptic fixation-error shift observed in `Large R1` and `Large R2`.

## 3. Diagnostic Findings & Mechanistic Scope

1. **Out-of-sample generalization gap (`[16161..16180]` → `[16181..16200]`):** On fresh unseen seeds `[16181..16200]`, lowering `r_set_hz: 14.0 -> 11.5 Hz` depressed `F1` across the entire hierarchy (`V1` `18.28 -> 16.30 Hz`, `PFC` `14.42 -> 12.75 Hz`), eroding `h_drop` in distal areas (`TEO` `4.14 -> 2.73 Hz`, `16/20`; `FEF` `3.08 -> 2.25 Hz`, `16/20`; `PFC` `3.37 -> 2.63 Hz`, `18/20`) and compressing `Full − C0` below significance in `TEO`, `FEF`, and `PFC`.
2. **Per-arm abort attribution (new observability):** `v3` confirms `c0_fast_only = 1` and `no_flash_c0 = 1` (`c0_minus_no_max_abs_hz == 0.0`, consistent with a recurring ~`1/20` `u_dep = 0` abort risk; whether `v3`'s two `C0` aborts share one seed or occurred pre-flash is inferred from the `v2` seed `16166` replay because `per_seed_c0`/`per_seed_nf_c0` are not serialized), and `hab_full` itself aborted on seed `16185` (`r_set_hz = 11.5 Hz` did not eliminate closed-loop gaze aborts).
3. **Mechanistic Scope & Boundary:** Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Preserves `v1` (`7cc18186`), `v2` (`3175ef82`), and `v3` receipts immutably. Note that `LR3-G4c` is `NaN`-tainted by incomplete seed `16185` rather than a demonstrated recovery failure; no seed exclusion or threshold relaxation is applied. Does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r3_v3_v0_schematic.png`](figures/large_r3_v3_v0_schematic.png)
- `V1`: [`figures/large_r3_v3_v1_spont_raster.png`](figures/large_r3_v3_v1_spont_raster.png)
- `V2`: [`figures/large_r3_v3_v2_closed_loop.png`](figures/large_r3_v3_v2_closed_loop.png)
- `V3`: [`figures/large_r3_v3_v3_atlas.png`](figures/large_r3_v3_v3_atlas.png) *(honestly titled `passed = False, r_set=11.5 Hz`; Panel C blank because `rec_hz = NaN`)*

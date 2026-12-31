# Pre-Execution Specification: Tier 3 `Large` — Rung 3 `v5` (`fixation longterm habituation`, `flash_pA = 250.0 pA`, `n = 20`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Large R3 v1` (`7cc18186`, `5/6` / `7/9`) · `v2` (`3175ef82`, `4/6` / `5/9`) · `v3` (`e2981308`, `4/6` / `4/9`) · `v4` (`2cdc515a`, `5/6` / `7/9`, `0/120` aborts, critic `ACCEPT 96/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`, `5474` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R3_V5_DEV_SEEDS_20 = [16321..16340]`** (`dt=0.05 ms` on `[16321..16323]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, locked confirmatory `[16127..16134]`, diagnostic `{16135, 16136}`, `R3 v1` `[16141..16150]`, reserved `R4` `[16151..16160]`, `R3 v2` `[16161..16180]`, `R3 v3` `[16181..16200]`, reserved `R5–R8` `[16201..16300]`, and `R3 v4` `[16301..16320]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r3_lthab_v5.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r3_v5_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed Screen Basis

**Single principal delta relative to `Large R3 v4` (`2cdc515a`):**
- **`flash_pA`: `180.0 -> 250.0 pA`** (`LARGE_R3_V5_PARAMS = LiteR3Params(r1=LiteR1Params(motor_gain=0.35), flash_pA=250.0)`).
- Strictly unchanged vs `v4`: `r1.motor_gain = 0.35`, `u_dep = 1.20 /(Hz·s)`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`, `evoked_window_steps = 6` (`120 ms`), `LARGE_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`, all other `LiteR1Params`, and all `9` `LR3-G1..LR3-G6` gate thresholds.

**Spent-seed screen evidence on `[16301..16320]` (zero fresh seeds touched):**
- **`0/420` per-batch trials aborted** across all `r1.motor_gain = 0.35` runs (`v4` `0/120`, depth screen `0/180` [9 arms × 20 seeds], flash screen `0/120` [6 arms × 20 seeds]; `320` globally unique `(seed, arm)` trials counting shared `nf_c0`/`c0_180`/`nf_hab` once: `120 + 120 + 80`).
- Comparing `tau_rec_75`, `udep_180`, `flash_230`, `flash_250`, and `flash_270` under exact frozen `lag_v2`:
  - `udep_180` degraded `n_pos >= 18/20` to `2/7`; `tau_rec_75` missed `LR3-G4b` in `FEF` (`p_sf = 0.06094`).
  - Raising stimulus contrast **`flash_pA: 180.0 -> 250.0 pA`** leaves pre-`F1` baseline and `NoFlash` stationarity (`max|stat_E| = 0.027 Hz`) untouched while pushing `V1..PFC` evoked rates cleanly above `r_set_hz = 14.0 Hz`, lifting `h_drop` from `2.20–2.67 Hz` → `3.47–5.04 Hz` (`p_sf <= 3e-5`), `Full − C0` from `+1.99..+3.24` → `+3.93..+6.56 Hz` (`p_sf <= 0.00059`), and `rec` from `1.88–3.41` → `3.25–5.32 Hz` (`p_sf <= 0.00064`), with `max_rate = 12.59 Hz` and `err_hab = 0.2883` (`0/80` aborts).
  - *Honest note:* On the spent draw `[16301..16320]`, `V1/V4/LIP` hit `19/20`, `TEO/PFC` hit `18/20`, and `V2/FEF` sat at `17/20` (likewise `flash_270` hit `min_npos = 17` with `V2/V4` at `17/20`, and `flash_230` hit `PFC 17/20`); `flash_250` offers the strongest balanced SNR and flat/negative `C0` (`-0.46..-1.53 Hz`) without `270 pA` saturation risk.
- **Preserved `v4` `1.0 s` `Large R1` initial-slew trade-off:** `motor_gain = 0.35` completed `10/10` on `Large R1` (`[16101..16110]`) with `mean_active_error = 0.5026` (exceeding `LR1-G3 < 0.50`, vs `0.4938` at `0.45`). `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`.

## 2. Qualification Gates (`LR3-G1..LR3-G6`, All 9 Keys Strictly Unchanged)

Identical to `Large R3 v1–v4` (`large_r3_lthab.py`), with `total_aborts == 0` in `LR3-G1` and `h_drop_n_pos >= math.ceil(0.9 * 20) == 18` in `LR3-G4a`:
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

Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `r1.motor_gain = 0.35`, `flash_pA = 250.0 pA`). Preserves `Large R3 v1` (`7cc18186`), `v2` (`3175ef82`), `v3` (`e2981308`), and `v4` (`2cdc515a`) `PARTIAL_NEGATIVE` receipts immutably. Does not retroactively modify `Large R1`/`R2`, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

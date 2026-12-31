# Pre-Execution Specification: Tier 3 `Large` — Rung 3 `v6` (`fixation longterm habituation`, `r1.motor_gain = 0.30`, `flash_pA = 250.0 pA`, `n = 20`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Large R3 v1` (`7cc18186`, `5/6` / `7/9`) · `v2` (`3175ef82`, `4/6` / `5/9`) · `v3` (`e2981308`, `4/6` / `4/9`) · `v4` (`2cdc515a`, `5/6` / `7/9`, `0/120` aborts, critic `ACCEPT 96/100`) · `v5` (`b7e0779a`, `4/6` / `6/9`, `2` `hab_full` aborts on `16327`/`16339`, critic `ACCEPT 97/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `eph_cross_area_edges = 0`, `5474` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R3_V6_DEV_SEEDS_20 = [16341..16360]`** (`dt=0.05 ms` on `[16341..16343]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, locked confirmatory `[16127..16134]`, diagnostic `{16135, 16136}`, `R3 v1` `[16141..16150]`, reserved `R4` `[16151..16160]`, `R3 v2` `[16161..16180]`, `R3 v3` `[16181..16200]`, reserved `R5–R8` `[16201..16300]`, `R3 v4` `[16301..16320]`, and `R3 v5` `[16321..16340]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r3_lthab_v6.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r3_v6_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed Diagnostic Basis

**Single principal delta relative to `Large R3 v5` (`b7e0779a`):**
- **`r1.motor_gain`: `0.35 -> 0.30`** (`LARGE_R3_V6_PARAMS = LiteR3Params(r1=LiteR1Params(motor_gain=0.30), flash_pA=250.0)`).
- Strictly unchanged vs `v5`: `flash_pA = 250.0 pA`, `u_dep = 1.20 /(Hz·s)`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`, `evoked_window_steps = 6` (`120 ms`), `LARGE_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}`, all other `LiteR1Params`, and all `9` `LR3-G1..LR3-G6` gate thresholds.

**Spent-seed diagnostic evidence on `v5` cohort `[16321..16340]` (zero fresh seeds touched):**
- **Stage 1 abort trace (`flash_pA = 250.0 pA`):**
  - At `mg = 0.35`, `hab_full` aborted once on `16327` (`start_s = 12.00`, `end_s = 13.02`, `peak_s = 12.54`, `peak_r = 1.3184`, `err = 0.4479`) and once on `16339` (`start_s = 14.42`, `end_s = 15.24`, `peak_s = 14.94`, `peak_r = 1.2090`, `err = 0.3721`). Because an abort resets `active_counter = 0`, `16327`'s excursion after `F5` (`11.72 s`) triggered a post-reset `F1` restart at `17.66 s` (`+4.64 s` after excursion end) followed by `F2..F6` before the `23.0 s` cap (never reaching `F_rec`), and `16339`'s excursion after `F6` (`13.36 s`) triggered a post-reset `F1` restart at `19.88 s` (`+4.64 s` after excursion end) followed by `F2..F4`.
  - At **`mg = 0.30`**, both `16327` (`hab`: `max_r_after_acq = 0.9867`, `c0`: `0.9991`) and `16339` (`hab`: `0.9932`, `c0`: `0.9820`) completed with **`0` aborts** and **`0` excursions** (`r <= 1.0` after initial acquisition). At `mg = 0.25`, all four hard-seed traces also had `0` aborts (`max_r_after_acq = 0.9857..0.9949`).
- **Stage 2 20-seed screen (`mg = 0.30`, `flash_pA = 250.0 pA`, `80` trials on `[16321..16340]`, `hab`/`nf_hab`/`c0`/`nf_c0` excluding the two `alpha = 0` arms run in full `120`-trial qualification, frozen `lag_v2`):**
  - **`0/80` aborts** (`hab = 0`, `nf_hab = 0`, `c0 = 0`, `nf_c0 = 0`), `all_psth_complete = true`, `max_cell_rate_hz = 12.398 Hz`, `max|stat_E| = 0.0852 Hz`, `err_hab = 0.2590`, `err_c0 = 0.2194`, `min_x_syn = 0.45`.
  - **`exact_G4 = true` (`7/7` areas on all 7 checks; `eligible = true`):**
    - `F1`: `18.218–20.613 Hz` (`> 5.0`).
    - `h_drop`: `4.549–7.101 Hz`, **`20/20` positive in all 7 areas**, `p_sf = 1.9073486328125e-06` (`2 / 2^20`) in all 7 areas.
    - `C0 h_drop`: `-0.862..+0.116 Hz` (flat/negative).
    - `Full − C0`: `+4.728..+7.714 Hz`, **`20/20` positive in all 7 areas**, `p_sf = 1.9073486328125e-06` in all 7 areas.
    - `rec`: `3.113–4.936 Hz`, `18–20/20` positive (`V1 = 18/20`, `TEO = 20/20`, others `19/20`), `p_sf <= 8.96453857421875e-05` (`PFC`).
  - Because `mg = 0.30` passed all eligibility criteria with `min_h_drop_n_pos = 20`, Stage 2 stopped at `mg = 0.30` (`"selected_mg": 0.3`).
- **Explicit `1.0 s` `Large R1` initial-slew trade-off:** On `Large R1` (`[16101..16110]`), `motor_gain = 0.30` completed `10/10` (`all_finite = true`, `max_cell_rate_hz = 15.179 Hz`) with `mean_active_error = 0.5151` (exceeding `LR1-G3 < 0.50`, vs `0.5026` at `0.35` and `0.4938` at `0.45`). `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`.

## 2. Qualification Gates (`LR3-G1..LR3-G6`, All 9 Keys Strictly Unchanged)

Identical to `Large R3 v1–v5` (`large_r3_lthab.py`), with `total_aborts == 0` in `LR3-G1` and `h_drop_n_pos >= math.ceil(0.9 * 20) == 18` in `LR3-G4a`:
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

Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `r1.motor_gain = 0.30`, `flash_pA = 250.0 pA`). Preserves `Large R3 v1` (`7cc18186`), `v2` (`3175ef82`), `v3` (`e2981308`), `v4` (`2cdc515a`), and `v5` (`b7e0779a`) `PARTIAL_NEGATIVE` receipts immutably. Does not retroactively modify `Large R1`/`R2`, and does not establish oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

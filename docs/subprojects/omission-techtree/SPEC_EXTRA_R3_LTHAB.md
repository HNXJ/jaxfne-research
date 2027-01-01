# Pre-Execution Specification: Tier 4 `Extra` — Rung 3 (`fixation longterm habituation`, 10 Areas, `N = 450`, `n = 20`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Extra R1 v1` (`76a1d59e`, `PARTIAL_NEGATIVE` preserved) · `Extra R1 v2` (`7f4cb6d5`, `QUALIFIED`, `kp_sens_pA = 320.0`, `motor_gain = 0.45`) · `Extra R2 v1` (`3950cd95`, `QUALIFIED`, `9/9` gate keys, `t20 = [10.2..89.1] ms`) · `Large R3 v6` (`bcc35f93`, `QUALIFIED`, `motor_gain = 0.30`, `flash_pA = 250.0 pA`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in both main runner and spawn workers; `build_adexeph_network("extra")`, `N = 450` = `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R3_DEV_SEEDS_20 = [17141..17160]`** (`dt = 0.05 ms` on `[17141..17143]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, and `R1 v2` overflow `[17301..17310]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r3_lthab_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Frozen Configuration & Diagnostic Pilot Basis

**Configuration (`EXTRA_R3_PARAMS`):**
```python
EXTRA_R3_PARAMS = LiteR3Params(
    r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.30),
    flash_pA=250.0,
)
```
- Carries forward `EXTRA_R1_V2_PARAMS`'s `kp_sens_pA = 320.0` paired with `Large R3 v6`'s validated `motor_gain = 0.30` and `flash_pA = 250.0 pA`.
- Unchanged vs `LiteR3Params` / `Large R3 v6`: `u_dep = 1.20 /(Hz·s)`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`, `flash_duration_steps = 5` (`100 ms`), `evoked_window_steps = 6` (`120 ms`), `active_duration_s = 16.0 s`, `max_total_s = 23.0 s`, and all other `LiteR1Params` (`max_sens_pA = 340.0`, `kd_sens_pA = 55.0`, `alpha_eph = 0.02`, `dt_ms = 0.1`).
- **Explicit parameter trade-off:** `Extra R1 v2` (`7f4cb6d5`) and `Extra R2 v1` (`3950cd95`) remain sealed verbatim at `motor_gain = 0.45`. `Extra R3` uses `motor_gain = 0.30` for continuous `16 s` sSTD habituation stability, mirroring `Large R3 v6`. Joint single-configuration qualification across all 8 rungs belongs to post-`32/32` unified consolidation.

**Lag alignment derived from sealed `Extra R2 v1` `t20` latencies (`floor(t20 / 20 ms)`):**
- `t20` (`[17111..17120]`): `V1=10.2`, `V2=18.6`, `V4=27.5`, `MT=37.6`, `TEO=47.0`, `TE=56.8`, `LIP=65.7`, `7A=73.7`, `FEF=81.4`, `PFC=89.1 ms`.
- Frozen map: `EXTRA_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "MT": 1, "TEO": 2, "TE": 2, "LIP": 3, "7A": 3, "FEF": 4, "PFC": 4}`.

**Phase 0 diagnostic pilot screen (`diag_seeds = [17135, 17136]`, `4` arms/candidate, `elapsed = 481.7 s`):**
*Important statistical scope:* `n = 2` is a diagnostic pilot screen only (not statistical qualification; smallest exact two-sided sign-flip `p = 0.5`). Formal developmental qualification runs strictly on the fresh unseen `20`-seed cohort `[17141..17160]`.

| Candidate | `kp` | `mg` | `flash` | Aborts | `comp` | `err` | `maxR` | `F1` min–max (Hz) | `h_drop` min–max (Hz) | `Full−C0` min–max (Hz) | `rec` min–max (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `kp320_mg045_fl180` | `320` | `0.45` | `180` | `0` | `2/2` | `0.2091` | `12.51` | `11.57–17.25` | `-1.16–3.59` | `-1.74–3.59` | `-0.29–3.07` |
| `kp320_mg045_fl250` | `320` | `0.45` | `250` | `0` | `2/2` | `0.2844` | `12.46` | `14.58–18.63` | `1.39–3.65` | `-0.81–4.80` | `4.17–6.77` |
| **`kp320_mg030_fl250`** | **`320`** | **`0.30`** | **`250`** | **`0`** | **`2/2`** | **`0.2070`** | **`12.49`** | **`15.63–22.80`** | **`4.17–6.42`** | **`3.82–6.83`** | **`3.47–7.18`** |
| `kp180_mg030_fl250` | `180` | `0.30` | `250` | `0` | `2/2` | `0.3098` | `12.42` | `14.00–19.56` | `1.91–6.94` | `3.24–7.70` | `0.17–5.38` |

## 2. Qualification Gates (`ER3-G1..ER3-G6`, All 9 Keys Strictly Unrelaxed)

Identical to `LR3-G1..LR3-G6` (`large_r3_lthab.py`) evaluated across all `10` areas (`h_drop_n_pos >= math.ceil(0.9 * 20) == 18`):
- `ER3-G1_frozen_parity_and_pref1_zero`: `alpha = 0` & `w_scale = 1` bitwise parity, `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `pref1_max_abs == 0.0` across `hab_full`, `c0_fast_only`, `hab_full_alpha000`.
- `ER3-G2_admissibility_x_bounds_and_stationarity`: `all_finite`, `x_syn in [0.45, 1.0]`, `max_cell_rate < 80 Hz`, mean `E in [1, 25] Hz`, mean `PV in [2, 50] Hz`, `|stat_E| < 1.5 Hz` across all `10` areas.
- `ER3-G3_continuous_16s_fixation`: `hab_full` completion `>= 90%`, `mean_active_error < 0.50`.
- `ER3-G4_habituation_falsifier_recovery`: composite (`ER3-G4a and ER3-G4b and ER3-G4c`).
- `ER3-G4a_habituation_depth`: all `10` areas `F1 > 5.0 Hz`, `h_drop > 2.0 Hz`, `n_pos >= 18/20`, `p_sf < 0.05`.
- `ER3-G4b_falsifier_separation`: all `10` areas `Full − C0 > 1.5 Hz`, `p_sf < 0.05`.
- `ER3-G4c_spontaneous_recovery`: all `10` areas `rec_hz > 1.0 Hz`, `p_sf < 0.05`.
- `ER3-G5_ephaptic_dt_and_determinism`: `dt = 0.05 ms` (`[17141..17143]`) `6/6` completed, finite, `max_cell_rate < 80 Hz`, all `10` areas `h_drop > 0` & `rec > 0`; repeat-run (`seed = 17141`) `max_rel_diff <= 0.01`.
- `ER3-G6_visualizations_generated`: exact `{"V0","V1","V2","V3"}` PNG files `> 1000 B`, relative paths, non-overlapping above/below-axes legends (above-axes on `V0` Panel B, `V1`, `V2` Panels 1–3, `V3` Panels B–C; below-axes on `V3` Panel A), distinct Tol wine `#882255` for `TE`, `V3` suptitle matching final `passed`.

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16 s` non-reset presynaptic E→E `sSTD` habituation and spontaneous recovery during autonomous fixation across `10` laminar `AdexEph TFNE` areas (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Does not establish oddball, omission, working-memory, biophysical uniqueness, or biological validation, and does not retroactively alter `Extra R1 v1/v2` or `Extra R2 v1`.

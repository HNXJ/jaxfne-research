# Pre-Execution Specification: Tier 4 `Extra` — Rung 5 (`fixation oglo`, `v1`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Extra R4 v4` `QUALIFIED` (`origin/dev@a13905f8`, `6/6` PASS / `10/10` keys, `0/428` aborts)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("extra")`, `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`EXTRA_R5_DEV_SEEDS_20 = [17391..17410]`** (`n = 20`, `dt = 0.05 ms` on `[17391..17396]`, matching `Lite R5 v9`, `Mid R5 v2`, and `Large R5 v1`; strictly disjoint from `Extra R1–R2` `[17101..17120]`, locked confirmatory `[17127..17134]`, diagnostic `[17135..17138]`, `R3 v1`/`R4 v1` `[17141..17170]`, legacy reserved `[17171..17210]`, and `R1 v2`/`R3 v2–v3`/`R4 v2–v4` `[17301..17390]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r5_oglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r5_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Inherited Baseline and Diagnostic Selection (`[17135..17138]`)

- **Inherited `Extra R4 v4` controller and timeout margin:** `r1.kp_sens_pA = 320.0`, `r1.motor_gain = 0.20`, `acq_margin_s = 14.0` (`max_total_s = 30.6 s`). `run_extra_oglo_trial` honors `p4.max_total_s - p4.active_duration_s` instead of the hardcoded `+ 7.0 s` in `lite_r5_oglo.py:192`, while matching `run_adexeph_oglo_trial` bit-for-bit under `LiteR4Params()`.
- **Frozen `LiteR5Params` values (unchanged):** `g_om_pA = 600.0`, `e_om_thr = 0.05`, `veto_gain = 4.0`, `osc_periods_s = (0.32, 0.40, 0.50, 0.64, 0.80)`, `damping_cycles = 1.6`, `eta_osc = 10.0`, `th_temp = 0.12`, `th_temp_width = 0.25`, `w_conc_thr = 0.05`, `w_conc_width = 0.05`, `om_win_len_steps = 8` (`160 ms`), `r4_win_steps = [805, 813)` (`[0, 160) ms`).
- **Three minimal existing-field / readout-alignment deltas (zero new equations, zero relaxed gates):**
  1. **`om_win_offset_steps = 4` (`[809, 817)` = `[+80, +240) ms` == `EXTRA_R3_AREA_LAG_STEPS["PFC"]`) + area-lag-aligned `om_hz` (`om_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS`):** `V1` is read at `[805, 813)` and `PFC` at `[809, 817)` (matching the `Extra R4 v3/v4` `R2`-lag-aligned readout convention; legacy uniform `[807, 815)` metrics are preserved in `unshifted_807_815_summary` and `om_hz_uniform_807_815`).
  2. **`om_lag_steps = 2` (`40 ms`):** exact `Mid → Large → Extra` `R2 t20_PFC` conduction scaling (`50.0 → 67.9 → 89.1 ms`, corresponding to `0 → 1 → 2` `20 ms` control steps).
  3. **`kappa_osc = 0.85`** (existing `LiteR5Params` field; lifts 10-area resonator SNR above `kp = 320 / mg = 0.20` baseline onset noise while keeping `NoStim` silent and `AAAA_std` `e_om_mean < 0.05`).

### Diagnostic Phase Summary on Unused `[17135..17138]`

- **Phase A — Unaligned `om_win = [807, 815)` active pilot (`om_lag in {1, 2, 3}`, `144/144` completed, `0` aborts):**
  - `om_lag = 1`: `std_eom = 0.0340`, `pt = (0.160, 0.081)`, `PFC AO−NS = -0.74`, `BO−NS = -1.82`, `id_flip = +2.34 Hz`.
  - `om_lag = 2`: `std_eom = 0.0075`, `pt = (0.071, 0.221)`, `PFC AO−NS = -2.47`, `BO−NS = -1.35`, `id_flip = +5.99 Hz`.
  - `om_lag = 3`: `std_eom = 0.0558`, `pt = (0.460, 0.231)`, `PFC AO−NS = +1.17`, `BO−NS = -1.22`, `id_flip = +7.81 Hz`.
- **Phase B — Passive (`g_om_pA = 0.0`) trace diagnostic + offline screen (`24/24` completed, `0` aborts):**
  - 10-area conduction latency shifts `p_temp` onset to steps `809–810` (`+80..+100 ms`), peaking at step `813` (`+160 ms`: `0.423` on `AAAA_omit`, `0.431` on `AAAB_omit`), while `11/12` passive trials entrained cleanly to `T = 0.50 s` (`c_ent = 1.00`).
  - Active `off = 4, lag = 0` (`kappa_osc = 0.55`) revealed that shifting `V1` forward to `[809, 817)` breaks `V1` silence (`-0.91 / -1.43 Hz`), motivating area-lag-aligned `om_hz` (`V1` at `[805, 813)`).
  - Offline replay across `kappa_osc × om_lag` identified `kp080_lag2` (`pt = (0.612, 0.686)`, `dJ = +0.561`, `dC = +0.342`, `ns = 0.004`, `std_eom = 0.0240`) and `kp085_lag2` (`pt = (0.660, 0.749)`, `dJ = +0.602`, `dC = +0.373`, `ns = 0.007`, `std_eom = 0.0284`).
- **Phase C — Active closed-loop candidate pilot (`om_win_offset_steps = 4`, `V1` `[805, 813)`, `96/96` completed, `0` aborts):**

| Diagnostic metric (`[17135..17138]`) | `kappa_osc = 0.80, om_lag = 2` | `kappa_osc = 0.85, om_lag = 2` (selected) |
|---|---:|---:|
| `total_aborts` / `max_cell_rate_hz` | `0` / `13.1` | `0` / `13.3` |
| `NoStim p_temp` / `max(e_om_mean)` | `0.0017` / `0.0000` | `0.0041` / `0.0000` |
| `AAAA_std max(e_om_mean)` | `0.0417` | **`0.0340`** |
| `p_temp` `AAAA_omit` / `AAAB_omit` | `0.653` / `0.487` | `0.519` / **`0.814`** |
| `p_temp` `AO−Jitter` / `AO−CoOmit` | `+0.650` / `+0.560` | `+0.409` / `+0.460` |
| `PFC` `AO−NS` / `BO−NS` (Hz) | `+3.86` / `+1.87` | **`+6.21` / `+5.69`** |
| `PFC` `AO−Jitter` / `AO−CoOmit` (Hz) | `+5.56` / `+2.30` | **`+7.12` / `+5.43`** |
| `PFC` `AO−C0` / `BO−C0` / `AO−AAA__std` (Hz) | `+3.34` / `+0.04` / `-0.35` | **`+5.69` / `+3.86` / `+4.51`** |
| `V1[805:813]` `dev−AO` / `std−AO` (Hz) | `+6.47` / `+4.77` | `+6.34` / `+4.56` |
| `id_bias` `AO` / `BO` (Hz) | `+5.73` / `-9.38` | **`+11.20` / `-10.16`** |
| `id_flip` / `id_flip Full−C0` (Hz) | `+15.10` / `+19.01` | **`+21.35` (`4/4`) / `+25.26`** |
| `R4` compat `V1 dev−std` / `PFC dev−std` (Hz) | `+1.69` / `+2.99` (`lag +3.65`) | `+1.78` / `+2.56` (`lag +5.51`) |

- **Sample size (`n = 20`):** `240` main `dt = 0.1 ms` trials (`12` CRN conditions × `20` seeds) + `30` `dt = 0.05 ms` trials (`5` conditions × `[17391..17396]`) = `270` total trials, balanced spawn dispatch (`dt005` single-condition tasks first, then 3-condition main chunks), persistent XLA caching in main and worker processes.

## 2. Qualification Gates (`ER5-G1..ER5-G6`, Exact Frozen `Lite/Mid/Large R5` Thresholds)

- **`ER5-G1_parity_psth_aborts_and_zero_leak`:** Cross-path `g_om_pA = 0.0` vs `run_large_glo_trial(..., e_lag_steps=0)` (`max_rate_diff_hz == 0.0`, `max_v_corr_diff == 0.0`, `max_yhat_diff == 0.0`, `max_t_mat_diff == 0.0`, `max_e_prev_diff == 0.0`), `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `max_pre_p4_leak_hz == 0.0`.
- **`ER5-G2_admissibility_bounds_and_stationarity`:** `all_finite`, `max_cell_rate < 80.0 Hz`, `x_syn in [0.45, 1.0]`, `y_hat in [0.0, 1.0]`, `p_temp in [0.0, 1.0]`, `AAAA_omit` area rates `E in [1.0, 25.0] Hz` and `PV in [2.0, 50.0] Hz` across all 10 areas, `NoStim |drift_e| < 1.5 Hz` across all 10 areas, `NoStim p_temp < 0.05`, `NoStim max(e_om_mean) < 0.05`.
- **`ER5-G3_continuous_16s_fixation`:** `n_completed >= 18/20` (`ceil(0.9 * n)`) and `active_err.mean < 0.50` across all 12 conditions.
- **`ER5-G4a_tempo_entrainment_specificity`:** `AAAA_omit` and `AAAB_omit` `p_temp > 0.30`; `AO−Jitter p_temp > 0.20` (`p_sf < 0.05`); `AO−CoOmit p_temp > 0.25` (`p_sf < 0.05`); `NoStim p_temp < 0.05`.
- **`ER5-G4b_omission_vs_controls_and_v1_silence`:** `PFC` `AO−NS > 1.0`, `BO−NS > 1.0`, `AO−Jitter > 1.0`, `AO−CoOmit > 1.0` Hz (all `p_sf < 0.05`); `V1` `dev−AO > 1.0`, `std−AO > 0.5` Hz (all `p_sf < 0.05`).
- **`ER5-G4c_identity_flip_and_c0_collapse`:** `id_flip (AO−BO) > 4.0 Hz` (`n_pos >= 16/20` = `ceil(0.8 * n)`, `p_sf < 0.05`), `AAAA_omit id_bias > 0.0`, `AAAB_omit id_bias < 0.0`, `PFC AO−C0 > 1.0`, `BO−C0 > 1.0`, `id_flip Full−C0 > 3.0 Hz` (all `p_sf < 0.05`).
- **`ER5-G4d_r4_glo_backward_compat`:** `r4_compat_v1_dev_minus_std > 0.5 Hz` (`p_sf < 0.05`), `r4_compat_pfc_dev_minus_std > 1.0 Hz` (`p_sf < 0.05`) on `[805, 813)`.
- **`ER5-G4_oglo_dissociation_and_compat`:** `ER5-G4a and ER5-G4b and ER5-G4c and ER5-G4d`.
- **`ER5-G5_dt005_and_determinism`:** `dt = 0.05 ms` on `[17391..17396]` (`30` trials: `all_completed`, `0` aborts, `all_finite`, `max_cell_rate < 80.0 Hz`, `pfc_aaaa_omit_minus_nostim_hz > 0.0`, `id_flip_aaaa_minus_aaab_hz > 0.0`) and repeat-run `max_rel_diff <= 0.01`.
- **`ER5-G6_visualizations_generated`:** All 4 `V0–V3` PNGs saved under `docs/subprojects/omission-techtree/figures/` with relative paths, Tol wine `#882255` for `TE`, `V2` `pad=28`, and dynamic `V2` abort count.

Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.

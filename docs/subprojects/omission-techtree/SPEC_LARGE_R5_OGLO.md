# Pre-Execution Specification: Tier 3 `Large` — Rung 5 (`fixation oglo`, `v1`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R4 v2` `QUALIFIED` (`origin/dev@410923ee`, `6/6` PASS / `10/10` keys, `0/218` aborts)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` intra-column ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`LARGE_R5_DEV_SEEDS_20 = [16201..16220]`** (`n = 20`, `dt = 0.05 ms` on `[16201..16206]`, matching `Lite R5 v9` and `Mid R5 v2`; strictly disjoint from `Large R1–R2` `[16101..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `Large R3 v1` `[16141..16150]`, `Large R4 v1` `[16151..16160]`, `Large R3 v2–v3` `[16161..16200]`, reserved `R6–R8` `[16241..16300]`, `Large R3 v4–v6` `[16301..16360]`, and `Large R4 v2` `[16361..16370]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r5_oglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r5_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Inherited Baseline and Single Causal Tempo-Lag Delta

- **Inherited `Large R3 v6 / R4 v2` controller:** `r1.motor_gain = 0.30` inside `LARGE_R4_PARAMS` (0 aborts across 562 prior 16+ s `Large` trials: `R3 v6` 126 + `R4 v1` 218 + `R4 v2` 218). Note the previously documented `Large R1` (`1.0 s`) slew continuity trade-off (`10/10` completed, `mean_active_error = 0.5151` vs `0.50` at `mg = 0.45`; `Large R1` and `R2` remain sealed verbatim at `mg = 0.45`).
- **Frozen `LiteR5Params` values (unchanged):** `g_om_pA = 600.0`, `e_om_thr = 0.05`, `veto_gain = 4.0`, `osc_periods_s = (0.32, 0.40, 0.50, 0.64, 0.80)`, `damping_cycles = 1.6`, `kappa_osc = 0.55`, `eta_osc = 10.0`, `th_temp = 0.12`, `th_temp_width = 0.25`, `w_conc_thr = 0.05`, `w_conc_width = 0.05`, `om_win_steps = [807, 815)` (`[40, 200) ms`), `r4_win_steps = [805, 813)` (`[0, 160) ms`).
- **Single R5 causal delta (`om_lag_steps: 0 → 1` = `20 ms`):** `Large` adds ~`18 ms` stimulus-to-`PFC` latency over `Mid` (`t20 = 67.9 ms` vs `50.0 ms`). A 4-seed diagnostic pilot on unused diagnostic seeds `[16135..16138]` compared `om_lag_steps = 0` vs `1` across all 12 `OGLO_CONDITIONS` (`48` trials each, `0` aborts in both):

| Diagnostic metric (`[16135..16138]`) | `om_lag_steps = 0` | `om_lag_steps = 1` (selected) |
|---|---:|---:|
| `total_aborts` | `0` | `0` |
| `max_cell_rate_hz` | `12.72` | `12.74` |
| `NoStim p_temp` / `max(e_om_mean)` | `0.0019` / `0.0000` | `0.0019` / `0.0000` |
| `AAAA_std` / `AAAA_dev` `max(e_om_mean)` | **`0.0771`** / `0.0374` | **`0.0474`** / `0.0335` |
| `p_temp` `AAAA_omit` / `AAAB_omit` | `0.4241` / `0.4938` | `0.4133` / `0.4514` |
| `p_temp` `AO−Jitter` / `AO−CoOmit` | `0.4241` / `0.2984` | `0.4133` / **`0.4133`** |
| `PFC` `AO−NS` / `BO−NS` (Hz) | `+4.991` / `+3.299` | `+4.905` / `+3.472` |
| `PFC` `AO−Jitter` / `AO−CoOmit` (Hz) | `+6.424` / `+4.340` | **`+6.727`** / **`+5.295`** |
| `PFC` `AO−C0` / `BO−C0` / `AO−AAA__std` (Hz) | `+5.252` / `+2.778` / `+3.993` | `+5.165` / `+2.951` / `+2.300` |
| `V1` silence `dev−AO` / `std−AO` (Hz) | `+2.040` / `+1.042` | `+1.693` / `+0.955` |
| `id_bias` `AO` / `BO` (Hz) | `+12.760` / `-5.208` | `+12.500` / **`-11.198`** |
| `id_flip` / `id_flip Full−C0` (Hz) | `+17.969` / `+19.531` | **`+23.698`** / **`+25.260`** |
| `R4` compat `V1 dev−std` / `PFC dev−std` (Hz) | `+1.866` / `+3.212` | `+1.780` / **`+4.601`** |
| Realized `I_om` `AO[A]` / `BO[B]` mean (peak) (pA) | `121.7` (`180.7`) / `117.2` (`171.8`) | `127.6` (`185.7`) / `117.8` (`190.9`) |

Because `om_lag_steps = 0` exhibited present-tone `AAAA_std` `e_om_mean = 0.0771 > 0.05` (and weaker `AO−CoOmit` `p_temp` margin `0.2984`), `om_lag_steps = 1` (`20 ms`) is selected before touching `[16201..16220]`.
- **Sample size (`n = 20`):** Directly matches `Lite R5 v9` and `Mid R5 v2` (`240` main `dt = 0.1 ms` trials + `30` `dt = 0.05 ms` trials on `[16201..16206]` = `270` total trials), executed with balanced per-`(seed, cond_chunk)` spawn dispatch (`dt005` 1-condition tasks first, then 3-condition main chunks) and persistent XLA caching in main and worker processes.
- **12 paired CRN conditions (`OGLO_CONDITIONS`):** `AAAA_omit`, `AAAB_omit`, `AAA__std`, `AAAA_std`, `AAAA_dev`, `AAAA_jitter_omit`, `AAAA_coomit`, `NoStim`, `C0_AAAA_omit`, `C0_AAAB_omit`, `Alpha0_AAAA_omit`, `Alpha0_AAA__std`.

## 2. Qualification Gates (`LR5-G1..LR5-G6`, Exact Frozen `Lite/Mid R5` Thresholds)

- **`LR5-G1_parity_psth_aborts_and_zero_leak`:** Cross-path `g_om_pA = 0.0` vs `run_adexeph_glo_trial` (`max_rate_diff_hz == 0.0`, `max_v_corr_diff == 0.0`, `max_yhat_diff == 0.0`, `max_t_mat_diff == 0.0`, `max_e_prev_diff == 0.0`), `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `max_pre_p4_leak_hz == 0.0`.
- **`LR5-G2_admissibility_bounds_and_stationarity`:** `all_finite`, `max_cell_rate < 80.0 Hz`, `x_syn in [0.45, 1.0]`, `y_hat in [0.0, 1.0]`, `p_temp in [0.0, 1.0]`, `AAAA_omit` area rates `E in [1.0, 25.0] Hz` and `PV in [2.0, 50.0] Hz` across all 7 areas, `NoStim |drift_e| < 1.5 Hz` across all 7 areas, `NoStim p_temp < 0.05`, `NoStim max(e_om_mean) < 0.05`.
- **`LR5-G3_continuous_16s_fixation`:** `n_completed >= 18/20` (`ceil(0.9 * n)`) and `active_err.mean < 0.50` across all 12 conditions.
- **`LR5-G4a_tempo_entrainment_specificity`:** `AAAA_omit` and `AAAB_omit` `p_temp > 0.30`; `AO−Jitter p_temp > 0.20` (`p_sf < 0.05`); `AO−CoOmit p_temp > 0.25` (`p_sf < 0.05`); `NoStim p_temp < 0.05`.
- **`LR5-G4b_omission_vs_controls_and_v1_silence`:** `PFC` `AO−NS > 1.0`, `BO−NS > 1.0`, `AO−Jitter > 1.0`, `AO−CoOmit > 1.0` Hz (all `p_sf < 0.05`); `V1` `dev−AO > 1.0`, `std−AO > 0.5` Hz (all `p_sf < 0.05`).
- **`LR5-G4c_identity_flip_and_c0_collapse`:** `id_flip (AO−BO) > 4.0 Hz` (`n_pos >= 16/20` = `ceil(0.8 * n)`, `p_sf < 0.05`), `AAAA_omit id_bias > 0.0`, `AAAB_omit id_bias < 0.0`, `PFC AO−C0 > 1.0`, `BO−C0 > 1.0`, `id_flip Full−C0 > 3.0 Hz` (all `p_sf < 0.05`).
- **`LR5-G4d_r4_glo_backward_compat`:** `r4_compat_v1_dev_minus_std > 0.5 Hz` (`p_sf < 0.05`), `r4_compat_pfc_dev_minus_std > 1.0 Hz` (`p_sf < 0.05`) on `[805, 813)`.
- **`LR5-G4_oglo_dissociation_and_compat`:** `LR5-G4a and LR5-G4b and LR5-G4c and LR5-G4d`.
- **`LR5-G5_dt005_and_determinism`:** `dt = 0.05 ms` on `[16201..16206]` (`30` trials: `all_completed`, `0` aborts, `all_finite`, `max_cell_rate < 80.0 Hz`, `pfc_aaaa_omit_minus_nostim_hz > 0.0`, `id_flip_aaaa_minus_aaab_hz > 0.0`) and repeat-run `max_rel_diff <= 0.01`.
- **`LR5-G6_visualizations_generated`:** All 4 `V0–V3` PNGs saved under `docs/subprojects/omission-techtree/figures/` with relative paths and dynamic `V2` abort count.

Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.

# Synthesis: Tier 3 `Large` — Rung 5 (`fixation oglo`, `v1`) — **`QUALIFIED`**

**Date:** 2026-12-31  
**Author:** HN  
**Verdict:** **`QUALIFIED`** (`6/6` top-level / `10/10` gate keys `True`; zero threshold relaxation)  
**Freeze commit:** `c79e920a` (parent baseline `Large R4 v2` `QUALIFIED` at `410923ee`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Seeds:** `LARGE_R5_DEV_SEEDS_20 = [16201..16220]` (`n = 20`; `dt = 0.05 ms` on `[16201..16206]`; locked confirmatory `[16127..16134]` untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r5_oglo_v1.json`](../../../works/fixation-oglo/data/techtree_large_r5_oglo_v1.json) (`elapsed_s = 1144.66 s`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Mechanism and Continuity

- Inherits `Large R3 v6 / R4 v2` delayed-loop damping (`r1.motor_gain = 0.30`; documented `Large R1` `1.0 s` slew trade-off: `0.5151` at `mg = 0.30` vs `< 0.50` threshold and `0.4938` at `mg = 0.45`, unchanged) and frozen `LiteR5Params` (`g_om_pA = 600.0`, `e_om_thr = 0.05`, `veto_gain = 4.0`, `osc_periods_s = (0.32, 0.40, 0.50, 0.64, 0.80)`, `damping_cycles = 1.6`, `kappa_osc = 0.55`, `eta_osc = 10.0`, `th_temp = 0.12`, `th_temp_width = 0.25`, `w_conc_thr = 0.05`, `w_conc_width = 0.05`, `om_win_steps = [807, 815)`, `r4_win_steps = [805, 813)`).
- Single causal `R5` delta: `om_lag_steps = 1` (`20 ms`, selected from the `[16135..16138]` pilot where `om_lag_steps = 0` had present-tone `AAAA_std` `e_om_mean = 0.0771 > 0.05` vs `0.0474` at `om_lag_steps = 1`, matching the ~`17.9 ms` `Mid→Large` `PFC` `t20` latency delta).

## 2. Gate Summary (`LR5-G1..LR5-G6`, Exact Frozen `Lite/Mid R5` Thresholds)

| Gate | Key result | Status |
|---|---|---|
| `LR5-G1_parity_psth_aborts_and_zero_leak` | `g_om_pA = 0.0` cross-path parity all `0.0` (`seed = 16201`), `0` cross-area edges, `all_psth_complete = true`, `total_aborts = 0` (`0/240` main), `max_pre_p4_leak_hz = 0.0` | **PASS** |
| `LR5-G2_admissibility_bounds_and_stationarity` | `all_finite = true`, `max_cell_rate = 13.20 Hz < 80`, `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `p_temp ∈ [0.0, 1.0]`, `AAAA_omit` `E ∈ [4.34, 5.68] Hz` / `PV ∈ [7.44, 9.20] Hz`, `NoStim |drift_e| ∈ [0.059, 0.159] Hz < 1.5`, `NoStim p_temp = 0.0196 < 0.05`, `NoStim e_om_mean = 0.0 / 0.0` | **PASS** |
| `LR5-G3_continuous_16s_fixation` | `20/20` completed in all `12/12` conditions; `active_err.mean ∈ [0.1888, 0.2511] < 0.50` | **PASS** |
| `LR5-G4a_tempo_entrainment_specificity` | `p_temp`: `AAAA_omit = 0.3137`, `AAAB_omit = 0.3984`, `NoStim = 0.0196`; `AO−Jitter = +0.3060` (`20/20`, `p_sf = 1.91e-6`), `AO−CoOmit = +0.2910` (`17/20`, `p_sf = 1.53e-5`) | **PASS** |
| `LR5-G4b_omission_vs_controls_and_v1_silence` | `PFC`: `AO−NS = +1.806` (`p_sf = 0.0105`), `BO−NS = +1.797` (`p_sf = 0.0422`), `AO−Jitter = +3.698` (`p_sf = 3.81e-6`), `AO−CoOmit = +1.953` (`p_sf = 0.00452`) Hz; `V1`: `dev−AO = +2.344` (`p_sf = 3.81e-6`), `std−AO = +1.736` (`p_sf = 1.14e-5`) Hz | **PASS** |
| `LR5-G4c_identity_flip_and_c0_collapse` | `id_bias`: `AAAA_omit = +8.750`, `AAAB_omit = -8.594` Hz; `id_flip = +17.344` (`18/20`, `p_sf = 7.63e-6`); `PFC AO−C0 = +2.569` (`p_sf = 0.00135`), `BO−C0 = +2.396` (`p_sf = 0.00159`), `id_flip Full−C0 = +17.292` (`16/20`, `p_sf = 9.16e-5`) Hz | **PASS** |
| `LR5-G4d_r4_glo_backward_compat` | `V1 dev−std = +1.979` (`20/20`, `p_sf = 1.91e-6`), `PFC dev−std = +4.549` (`20/20`, `p_sf = 1.91e-6`) Hz on `[805, 813)` | **PASS** |
| `LR5-G4_oglo_dissociation_and_compat` | `LR5-G4a ∧ LR5-G4b ∧ LR5-G4c ∧ LR5-G4d` | **PASS** |
| `LR5-G5_dt005_and_determinism` | `dt = 0.05 ms` on `[16201..16206]` (`30` trials): `all_completed = true`, `0` aborts, `all_finite = true`, `max_cell_rate = 12.67 Hz`, `AO−NS = +5.584 Hz`, `id_flip = +21.007 Hz`; repeat-run `max_rel_diff = 0.0` | **PASS** |
| `LR5-G6_visualizations_generated` | All 4 `V0–V3` PNGs saved and visually inspected | **PASS** |

## 3. Primary Paired Contrasts (`n = 20`, exact `2^20` two-sided sign-flip `p_sf`)

| Contrast | Mean (SD) | SE | Wald 95% CI (`mean ± 1.96·SE`) | `n_pos` | `p_sf` |
|---|---:|---:|---|---:|---:|
| `p_temp` `AAAA_omit − Jitter` | `+0.3060` (`0.2037`) | `0.0455` | `[+0.2168, +0.3953]` | `20/20` | `1.91e-6` |
| `p_temp` `AAAA_omit − CoOmit` | `+0.2910` (`0.2229`) | `0.0498` | `[+0.1933, +0.3887]` | `17/20` | `1.53e-5` |
| `PFC` `AAAA_omit − NoStim` (Hz) | `+1.806` (`2.755`) | `0.616` | `[+0.598, +3.013]` | `15/20` | `0.0105` |
| `PFC` `AAAB_omit − NoStim` (Hz) | `+1.797` (`3.640`) | `0.814` | `[+0.202, +3.392]` | `15/20` | `0.0422` |
| `PFC` `AAAA_omit − Jitter` (Hz) | `+3.698` (`2.617`) | `0.585` | `[+2.551, +4.845]` | `19/20` | `3.81e-6` |
| `PFC` `AAAA_omit − CoOmit` (Hz) | `+1.953` (`2.646`) | `0.592` | `[+0.793, +3.113]` | `14/20` | `0.00452` |
| `PFC` `AAAA_omit − AAA__std` (Hz) | `-0.486` (`3.495`) | `0.781` | `[-2.018, +1.046]` | `6/20` | `0.550` |
| `V1` `AAAA_dev − AAAA_omit` (Hz) | `+2.344` (`1.151`) | `0.257` | `[+1.839, +2.848]` | `20/20` | `3.81e-6` |
| `V1` `AAAA_std − AAAA_omit` (Hz) | `+1.736` (`1.161`) | `0.260` | `[+1.227, +2.245]` | `18/20` | `1.14e-5` |
| `id_flip` `AAAA_omit − AAAB_omit` (Hz) | `+17.344` (`14.705`) | `3.288` | `[+10.899, +23.789]` | `18/20` | `7.63e-6` |
| `PFC` `AAAA_omit − C0_AAAA_omit` (Hz) | `+2.569` (`3.089`) | `0.691` | `[+1.216, +3.923]` | `16/20` | `0.00135` |
| `PFC` `AAAB_omit − C0_AAAB_omit` (Hz) | `+2.396` (`2.935`) | `0.656` | `[+1.110, +3.682]` | `16/20` | `0.00159` |
| `id_flip` `Full − C0` (Hz) | `+17.292` (`16.730`) | `3.741` | `[+9.960, +24.624]` | `16/20` | `9.16e-5` |
| `R4` compat `V1 dev − std` (Hz) | `+1.979` (`0.957`) | `0.214` | `[+1.560, +2.398]` | `20/20` | `1.91e-6` |
| `R4` compat `PFC dev − std` (Hz) | `+4.549` (`1.259`) | `0.282` | `[+3.997, +5.100]` | `20/20` | `1.91e-6` |
| `ephaptic` `PFC AAAA_omit (α=0.02 − 0.0)` | `+1.701` (`3.836`) | `0.858` | `[+0.020, +3.383]` | `14/20` | `0.0639` |
| `ephaptic` `PFC AAA__std (α=0.02 − 0.0)` | `+3.863` (`3.632`) | `0.812` | `[+2.271, +5.455]` | `17/20` | `8.77e-5` |

## 4. Current Proportionality and Preserved Nulls / Limitations

- **Realized omission current (`g_om_pA = 600.0`, `stim_pA = 220.0`, `g_ctx_pA = 640.0`):** `AAAA_omit` `I_om[A]` mean `75.47 pA` (peak `128.17 pA`) vs `I_om[B]` `11.23 pA` (`22.30 pA`); `AAAB_omit` `I_om[B]` mean `97.97 pA` (peak `159.64 pA`) vs `I_om[A]` `15.63 pA` (`29.01 pA`).
- **Residual present-tone `e_om`:** `AAAA_std` `e_om_mean[A] = 0.0374` (`I_om[A]` mean `14.90 pA`, peak `66.01 pA`), `AAAA_dev` `e_om_mean[A] = 0.0126` (`4.44 pA`, peak `29.41 pA`), well below omission trials.
- **Preserved un-gated boundary control (`AAA__std`):** `PFC` `AAAA_omit − AAA__std = -0.486 Hz` (`p_sf = 0.550`, `6/20` pos) with `AAA__std` `p_temp = 0.3649` and `id_bias = +9.323 Hz`, confirming (as in `Lite R5 v9` and `Mid R5 v2`) that the damped resonator bank responds to expected absence on both `AAAA_omit` and `AAA__std`.
- **Ephaptic omission ablation:** `ephaptic_pfc_aaaa_omit_diff = +1.701 Hz` (`p_sf = 0.0639`, marginally NS on the exact two-sided `2^20` sign-flip test despite the Wald interval `[+0.020, +3.383]` marginally excluding `0`), while `ephaptic_pfc_aaa__std_diff = +3.863 Hz` (`p_sf = 8.77e-5`). Note also that `Alpha0_AAAA_omit` maintains `id_bias = +7.396 Hz` and `p_temp = 0.3825` at lower baseline firing (`max_cell_rate = 6.65 Hz`).
- **Margin notes:** `AAAA_omit p_temp = 0.3137` clears `> 0.30` by `0.0137`, and `PFC BO−NS = +1.797 Hz` (`p_sf = 0.0422`) clears `< 0.05` modestly; both pass the frozen thresholds cleanly without modification.

## 5. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/large_r5_v0_schematic.png`](figures/large_r5_v0_schematic.png) — 7-area `S/M/D` schematic (`mg=0.30`, `om_lag=1 (20 ms)`, `g_om=600 pA`, clean right margin next to `ax1`) and block-diagonal ephaptic kernel (`0 cross-area / 5474 pairs`).
- **V1:** [`figures/large_r5_v1_spont_raster.png`](figures/large_r5_v1_spont_raster.png) — 1.0 s spontaneous 7-area raster (`seed = 16201`, `max = 13.0 Hz`, `v_corr = 0.2945`).
- **V2:** [`figures/large_r5_v2_closed_loop.png`](figures/large_r5_v2_closed_loop.png) — Continuous closed-loop `AAAA_omit`, `AAAB_omit`, `Jitter_omit`, and `NoStim` traces (`seed = 16201`, `0 aborts`).
- **V3:** [`figures/large_r5_v3_atlas.png`](figures/large_r5_v3_atlas.png) — Multi-seed 3-panel OGLO atlas (`passed = True`, `seeds = 16201..16220`): tempo entrainment specificity, `PFC` omission elevation vs `V1` silence, and symmetric `+8.75 / -8.59 Hz` identity flip collapsing near `0 Hz` under `C0`.

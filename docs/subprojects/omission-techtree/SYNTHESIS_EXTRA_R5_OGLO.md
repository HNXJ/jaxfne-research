# Synthesis: Tier 4 `Extra` — Rung 5 (`fixation oglo`, `v1`) — **`PARTIAL_NEGATIVE`**

**Date:** 2027-01-01  
**Author:** HN  
**Verdict:** **`PARTIAL_NEGATIVE`** (`7/10` gate keys `True`; sole miss `NoStim p_temp_om_mean = 0.0787` vs `< 0.05`, failing `ER5-G2`, `ER5-G4a`, and composite `ER5-G4`; zero threshold relaxation; preserved immutably before any `v2` single-delta successor)  
**Freeze commit:** `f520b0f7` (parent baseline `Extra R4 v4` `QUALIFIED` at `a13905f8`)  
**Engine:** `jaxfne==0.5.20` (CPU, `xla_cache_enabled = true`, `N = 450` across `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `7820` ephaptic pairs, `0` cross-area ephaptic edges)  
**Seeds:** `EXTRA_R5_DEV_SEEDS_20 = [17391..17410]` (`n = 20`; `dt = 0.05 ms` on `[17391..17396]`; locked confirmatory `[17127..17134]` untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r5_oglo_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r5_oglo_v1.json) (`elapsed_s = 1502.52 s`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen Configuration

- Inherits `Extra R4 v4` (`kp_sens_pA = 320.0`, `motor_gain = 0.20`, `acq_margin_s = 14.0`, `max_total_s = 30.6 s`) and all frozen `LiteR5Params` defaults (`g_om_pA = 600.0`, `e_om_thr = 0.05`, `veto_gain = 4.0`, `damping_cycles = 1.6`, `eta_osc = 10.0`, `th_temp = 0.12`, `th_temp_width = 0.25`, `w_conc_thr = 0.05`, `w_conc_width = 0.05`).
- `Extra R5 v1` deltas: `om_win_offset_steps = 4` (`[809, 817)` = `[+80, +240) ms`), `om_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS` (`V1` `[805, 813)` → `PFC` `[809, 817)`), `om_lag_steps = 2` (`40 ms`), `kappa_osc = 0.85`.

## 2. Gate Summary (`ER5-G1..ER5-G6`, Exact Frozen `Lite/Mid/Large R5` Thresholds)

| Gate | Key result | Status |
|---|---|---|
| `ER5-G1_parity_psth_aborts_and_zero_leak` | `g_om_pA = 0.0` cross-path parity all `0.0` (`seed = 17391`), `0` cross-area edges, `all_psth_complete = true` (`240/240`), `total_aborts = 0`, `max_pre_p4_leak_hz = 0.0` | **PASS** |
| `ER5-G2_admissibility_bounds_and_stationarity` | `all_finite = true`, `0` `NaN`/`Infinity`, `max_cell_rate = 13.47 Hz < 80`, `x_syn ∈ [0.450, 1.000]`, `y_hat ∈ [0.000, 1.000]`, `p_temp ∈ [0.000, 1.000]`, `AAAA_omit` `E ∈ [4.486, 5.794] Hz` / `PV ∈ [7.372, 9.427] Hz`, `NoStim |drift_e| ∈ [0.0389, 0.1122] Hz < 1.5`, `NoStim e_om_mean = 0.0 / 0.0`; **sole miss:** `NoStim p_temp_om_mean = 0.0787` (need `< 0.05`) | **FAIL** |
| `ER5-G3_continuous_16s_fixation` | `20/20` completed in all `12/12` conditions; `active_err.mean ∈ [0.1389, 0.1960] < 0.50` | **PASS** |
| `ER5-G4a_tempo_entrainment_specificity` | `p_temp`: `AAAA_omit = 0.6720`, `AAAB_omit = 0.6975`, `AO−Jitter = +0.5784` (`19/20`, `p_sf = 5.72e-6`), `AO−CoOmit = +0.5073` (`18/20`, `p_sf = 1.53e-5`); **sole miss:** `NoStim p_temp = 0.0787` (need `< 0.05`) | **FAIL** |
| `ER5-G4b_omission_vs_controls_and_v1_silence` | `PFC`: `AO−NS = +4.7743` (`p_sf = 5.15e-5`), `BO−NS = +5.3993` (`p_sf = 1.60e-4`), `AO−Jitter = +6.1024` (`p_sf = 2.48e-5`), `AO−CoOmit = +5.3472` (`p_sf = 2.48e-5`) Hz; `V1`: `dev−AO = +6.3194` (`20/20`, `p_sf = 1.91e-6`), `std−AO = +4.5486` (`20/20`, `p_sf = 1.91e-6`) Hz | **PASS** |
| `ER5-G4c_identity_flip_and_c0_collapse` | `id_bias`: `AAAA_omit = +15.573`, `AAAB_omit = -11.250` Hz; `id_flip = +26.8229` (`19/20`, `p_sf = 5.72e-6`); `PFC AO−C0 = +5.1302` (`p_sf = 4.01e-5`), `BO−C0 = +5.6424` (`p_sf = 3.05e-5`), `id_flip Full−C0 = +26.1458` (`18/20`, `p_sf = 1.53e-5`) Hz | **PASS** |
| `ER5-G4d_r4_glo_backward_compat` | `V1 dev−std = +1.7708` (`19/20`, `p_sf = 3.81e-6`), `PFC dev−std = +2.9253` (`20/20`, `p_sf = 3.81e-6`; lag-aligned `+5.2778`, `20/20`, `p_sf = 1.91e-6`) Hz | **PASS** |
| `ER5-G4_oglo_dissociation_and_compat` | `ER5-G4a` failed (`NoStim p_temp = 0.0787`) | **FAIL** |
| `ER5-G5_dt005_and_determinism` | `dt = 0.05 ms` on `[17391..17396]` (`30` trials): `all_completed = true`, `0` aborts, `all_finite = true`, `max_cell_rate = 13.05 Hz`, `AO−NS = +5.1794 Hz`, `id_flip = +28.2986 Hz`; repeat-run `max_rel_diff = 0.0` | **PASS** |
| `ER5-G6_visualizations_generated` | All 4 `V0–V3` PNGs saved and visually inspected | **PASS** |

## 3. Primary Paired Contrasts (`n = 20`, exact `2^20` two-sided sign-flip `p_sf`)

Note: shared `_summary_stats` uses `z = 1.96` rather than `t_{0.975,19} = 2.093` for `ci95_low`/`ci95_high`; no gate reads `ci95`.

| Contrast | Mean (SD) | SE | `n_pos` | `p_sf` |
|---|---:|---:|---:|---:|
| `p_temp` `AAAA_omit − Jitter` | `+0.5784` (`0.2840`) | `0.0635` | `19/20` | `5.72e-6` |
| `p_temp` `AAAA_omit − CoOmit` | `+0.5073` (`0.3187`) | `0.0713` | `18/20` | `1.53e-5` |
| `PFC` `AAAA_omit − NoStim` (Hz) | `+4.7743` (`4.5571`) | `1.0190` | `18/20` | `5.15e-5` |
| `PFC` `AAAB_omit − NoStim` (Hz) | `+5.3993` (`4.8152`) | `1.0767` | `16/20` | `1.60e-4` |
| `PFC` `AAAA_omit − Jitter` (Hz) | `+6.1024` (`4.3570`) | `0.9742` | `19/20` | `2.48e-5` |
| `PFC` `AAAA_omit − CoOmit` (Hz) | `+5.3472` (`3.7212`) | `0.8321` | `18/20` | `2.48e-5` |
| `PFC` `AAAA_omit − AAA__std` (Hz) | `+1.1111` (`5.3286`) | `1.1915` | `10/20` | `0.3616` |
| `V1` `AAAA_dev − AAAA_omit` (Hz) | `+6.3194` (`1.1713`) | `0.2619` | `20/20` | `1.91e-6` |
| `V1` `AAAA_std − AAAA_omit` (Hz) | `+4.5486` (`1.1344`) | `0.2537` | `20/20` | `1.91e-6` |
| `id_flip` `AAAA_omit − AAAB_omit` (Hz) | `+26.8229` (`15.9412`) | `3.5646` | `19/20` | `5.72e-6` |
| `PFC` `AAAA_omit − C0_AAAA_omit` (Hz) | `+5.1302` (`3.9286`) | `0.8785` | `18/20` | `4.01e-5` |
| `PFC` `AAAB_omit − C0_AAAB_omit` (Hz) | `+5.6424` (`4.4475`) | `0.9945` | `17/20` | `3.05e-5` |
| `id_flip` `Full − C0` (Hz) | `+26.1458` (`17.3315`) | `3.8754` | `18/20` | `1.53e-5` |
| `R4` compat `V1 dev − std` (Hz) | `+1.7708` (`1.0741`) | `0.2402` | `19/20` | `3.81e-6` |
| `R4` compat `PFC dev − std` (Hz) | `+2.9253` (`1.7627`) | `0.3941` | `20/20` | `3.81e-6` |
| `R4` compat `PFC dev − std` (lag-aligned, Hz) | `+5.2778` (`1.4187`) | `0.3172` | `20/20` | `1.91e-6` |
| `ephaptic` `PFC AAAA_omit (α=0.02 − 0.0)` (Hz) | `+4.7135` (`5.4022`) | `1.2080` | `16/20` | `8.89e-4` |
| `ephaptic` `PFC AAA__std (α=0.02 − 0.0)` (Hz) | `+4.6094` (`4.6705`) | `1.0444` | `16/20` | `5.05e-4` |

## 4. Transparency Diagnostics, Preserved Nulls, and Root Cause

- **Current proportionality (`g_om_pA = 600.0`, `stim_pA = 220.0`, `g_ctx_pA = 640.0`):** `AAAA_omit` `I_om[A]` mean `146.21 pA` (peak `229.34 pA`); `AAAB_omit` `I_om[B]` mean `152.62 pA` (peak `236.12 pA`).
- **Residual present-tone `e_om`:** `AAAA_std` `e_om_mean = (0.0430, 0.0122)` (`< 0.05`), `AAAA_dev` `(0.0118, 0.0027)`, `NoStim` `(0.0000, 0.0000)`.
- **Legacy uniform `[807, 815)` summary (`unshifted_807_815_summary`):** `p_temp` `AAAA_omit = 0.5291`, `AAAB_omit = 0.5673`; `PFC AO−NS = +2.2309 Hz` (`13/20`, `p_sf = 0.0195`), `BO−NS = +2.9340 Hz` (`16/20`, `p_sf = 0.00291`); `V1 dev−AO = +2.0399 Hz` (`18/20`, `p_sf = 1.53e-5`), `std−AO = +1.9618 Hz` (`19/20`, `p_sf = 3.81e-6`).
- **Preserved un-gated boundary control (`AAA__std`):** `PFC` `AAAA_omit − AAA__std = +1.1111 Hz` (`10/20`, `p_sf = 0.3616`), with `AAA__std` `p_temp = 0.6181` and `id_bias = +10.313 Hz`.
- **Ephaptic omission ablation:** In contrast to `Large R5` (`+1.701 Hz, p_sf = 0.0639`), `Extra R5 v1` shows a large ephaptic boost on both `AAAA_omit` (`+4.7135 Hz, 16/20, p_sf = 8.89e-4`) and `AAA__std` (`+4.6094 Hz, 16/20, p_sf = 5.05e-4`).
- **Exact root cause of `PARTIAL_NEGATIVE`:** Under `kappa_osc = 0.85` with `w_conc_thr = 0.05` and `th_temp = 0.12`, `NoStim p_temp_om_mean = 0.0787` (vs `0.0041` on the 4-seed pilot, missing `< 0.05` by `0.0287`; `INFERRED` from passive trace inspection: spontaneous `NoStim` `PFC(M)` fluctuations occasionally push `r_temp` past `th_temp` when `kappa_osc` is raised to `0.85`), even though `NoStim e_om_mean = 0.0000` and all signal margins are enormous (`pt_AO = 0.6720`, `pt_BO = 0.6975`, `dJ = +0.5784`, `dC = +0.5073`, `id_flip = +26.82 Hz`).

## 5. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/extra_r5_v0_schematic.png`](figures/extra_r5_v0_schematic.png) — 10-area `S/M/D` schematic (Tol wine `#882255` for `TE`, `kappa_osc=0.85, om_lag=2 (40 ms), om_win=R2-lag(off=4), max_t=30.6 s`) and block-diagonal ephaptic kernel (`0 cross-area / 7820 pairs`).
- **V1:** [`figures/extra_r5_v1_spont_raster.png`](figures/extra_r5_v1_spont_raster.png) — 1.0 s spontaneous 10-area raster (`seed = 17391`, `max = 14.0 Hz`, `v_corr = 0.3409`).
- **V2:** [`figures/extra_r5_v2_closed_loop.png`](figures/extra_r5_v2_closed_loop.png) — Continuous closed-loop OGLO traces (`seed = 17391`, `kp = 320`, `mg = 0.20`, `aborts = 0`, `pad = 28`).
- **V3:** [`figures/extra_r5_v3_atlas.png`](figures/extra_r5_v3_atlas.png) — Multi-seed 10-area OGLO atlas (`passed = False`, `seeds = 17391..17410`, `n = 20`): strong tempo entrainment, omission vs control elevation, and symmetric `+15.57 / -11.25 Hz` identity flip collapsing near `0 Hz` under `C0`.

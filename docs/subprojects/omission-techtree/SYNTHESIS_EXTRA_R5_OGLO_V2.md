# Synthesis: Tier 4 `Extra` — Rung 5 (`fixation oglo`, `v2`) — **`QUALIFIED`**

**Date:** 2027-01-01  
**Author:** HN  
**Verdict:** **`QUALIFIED`** (`6/6` top-level / `10/10` gate keys `True`; zero threshold relaxation)  
**Freeze commit:** `6d4566d5` (parent negative baseline `Extra R5 v1` `PARTIAL_NEGATIVE` at `2b17a286`, preserved immutably)  
**Engine:** `jaxfne==0.5.20` (CPU, `xla_cache_enabled = true`, `N = 450` across `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `7820` ephaptic pairs, `0` cross-area ephaptic edges)  
**Seeds:** `EXTRA_R5_V2_DEV_SEEDS_20 = [17411..17430]` (`n = 20`; `dt = 0.05 ms` on `[17411..17416]`; locked confirmatory `[17127..17134]` untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r5_oglo_v2.json`](../../../works/fixation-oglo/data/techtree_extra_r5_oglo_v2.json) (`elapsed_s = 1509.07 s`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single-Delta Succession from `Extra R5 v1`

- Inherits `Extra R4 v4` (`kp_sens_pA = 320.0`, `motor_gain = 0.20`, `acq_margin_s = 14.0`, `max_total_s = 30.6 s`) and `Extra R5 v1` (`om_win_offset_steps = 4`, `om_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS`, `om_lag_steps = 2`, `kappa_osc = 0.85`).
- **Single delta:** `w_conc_thr: 0.05 → 0.10` (existing `LiteR5Params` entrainment-confidence threshold; zero new equations, zero relaxed gates, exact `g_om_pA = 0.0` cross-path parity with `run_large_glo_trial`).
- **Outcome vs `v1` (`2b17a286`):** `NoStim p_temp_om_mean` dropped from `0.0787` (`FAIL`) to **`0.0016`** (`31×` below `< 0.05`), while `AAAA_coomit` dropped `0.1647 → 0.0059` and `AAAA_jitter_omit` dropped `0.0936 → 0.0177`.

## 2. Gate Summary (`ER5-G1..ER5-G6`, Exact Frozen `Lite/Mid/Large R5` Thresholds)

| Gate | Key result | Status |
|---|---|---|
| `ER5-G1_parity_psth_aborts_and_zero_leak` | `g_om_pA = 0.0` cross-path parity all `0.0` (`seed = 17411`), `0` cross-area edges, `all_psth_complete = true` (`240/240`), `total_aborts = 0`, `max_pre_p4_leak_hz = 0.0` | **PASS** |
| `ER5-G2_admissibility_bounds_and_stationarity` | `all_finite = true`, `0` `NaN`/`Infinity`, `max_cell_rate = 13.21 Hz < 80`, `x_syn ∈ [0.450, 1.000]`, `y_hat ∈ [0.000, 1.000]`, `p_temp ∈ [0.000, 1.000]`, `AAAA_omit` `E ∈ [4.496, 5.811] Hz` / `PV ∈ [7.372, 9.419] Hz`, `NoStim |drift_e| ∈ [0.0076, 0.0837] Hz < 1.5`, `NoStim p_temp = 0.0016 < 0.05`, `NoStim e_om_mean = 0.0 / 0.0` | **PASS** |
| `ER5-G3_continuous_16s_fixation` | `20/20` completed in all `12/12` conditions; `active_err.mean ∈ [0.1420, 0.1948] < 0.50` | **PASS** |
| `ER5-G4a_tempo_entrainment_specificity` | `p_temp`: `AAAA_omit = 0.5892`, `AAAB_omit = 0.6066`, `NoStim = 0.0016`; `AO−Jitter = +0.5715` (`19/20`, `p_sf = 3.81e-6`), `AO−CoOmit = +0.5833` (`19/20`, `p_sf = 3.81e-6`) | **PASS** |
| `ER5-G4b_omission_vs_controls_and_v1_silence` | `PFC`: `AO−NS = +5.4080` (`p_sf = 2.99e-4`), `BO−NS = +4.0712` (`p_sf = 1.45e-3`), `AO−Jitter = +5.9288` (`p_sf = 4.96e-5`), `AO−CoOmit = +6.0938` (`p_sf = 3.81e-5`) Hz; `V1`: `dev−AO = +6.5712` (`20/20`, `p_sf = 1.91e-6`), `std−AO = +5.0260` (`20/20`, `p_sf = 1.91e-6`) Hz | **PASS** |
| `ER5-G4c_identity_flip_and_c0_collapse` | `id_bias`: `AAAA_omit = +15.677`, `AAAB_omit = -10.677` Hz; `id_flip = +26.3542` (`19/20`, `p_sf = 1.14e-5`); `PFC AO−C0 = +5.3038` (`p_sf = 7.25e-5`), `BO−C0 = +3.9149` (`p_sf = 3.36e-4`), `id_flip Full−C0 = +29.6354` (`19/20`, `p_sf = 5.72e-6`) Hz | **PASS** |
| `ER5-G4d_r4_glo_backward_compat` | `V1 dev−std = +1.5451` (`19/20`, `p_sf = 9.54e-6`), `PFC dev−std = +2.3785` (`20/20`, `p_sf = 1.91e-6`; lag-aligned `+4.5312`, `20/20`, `p_sf = 1.91e-6`) Hz | **PASS** |
| `ER5-G4_oglo_dissociation_and_compat` | `ER5-G4a ∧ ER5-G4b ∧ ER5-G4c ∧ ER5-G4d` | **PASS** |
| `ER5-G5_dt005_and_determinism` | `dt = 0.05 ms` on `[17411..17416]` (`30` trials): `all_completed = true`, `0` aborts, `all_finite = true`, `max_cell_rate = 13.52 Hz`, `AO−NS = +7.5521 Hz`, `id_flip = +31.5972 Hz`; repeat-run `max_rel_diff = 0.0` | **PASS** |
| `ER5-G6_visualizations_generated` | All 4 `V0–V3` PNGs saved and visually inspected | **PASS** |

## 3. Primary Paired Contrasts (`n = 20`, exact `2^20` two-sided sign-flip `p_sf`)

Note: shared `_summary_stats` uses `z = 1.96` rather than `t_{0.975,19} = 2.093` for `ci95_low`/`ci95_high`; no gate reads `ci95`.

| Contrast | Mean (SD) | SE | `n_pos` | `p_sf` |
|---|---:|---:|---:|---:|
| `p_temp` `AAAA_omit − Jitter` | `+0.5715` (`0.2732`) | `0.0611` | `19/20` | `3.81e-6` |
| `p_temp` `AAAA_omit − CoOmit` | `+0.5833` (`0.2689`) | `0.0601` | `19/20` | `3.81e-6` |
| `PFC` `AAAA_omit − NoStim` (Hz) | `+5.4080` (`5.3966`) | `1.2067` | `17/20` | `2.99e-4` |
| `PFC` `AAAB_omit − NoStim` (Hz) | `+4.0712` (`4.8137`) | `1.0764` | `15/20` | `1.45e-3` |
| `PFC` `AAAA_omit − Jitter` (Hz) | `+5.9288` (`5.1134`) | `1.1434` | `17/20` | `4.96e-5` |
| `PFC` `AAAA_omit − CoOmit` (Hz) | `+6.0938` (`4.9606`) | `1.1092` | `17/20` | `3.81e-5` |
| `PFC` `AAAA_omit − AAA__std` (Hz) | `+1.9097` (`5.7453`) | `1.2847` | `12/20` | `0.1547` |
| `V1` `AAAA_dev − AAAA_omit` (Hz) | `+6.5712` (`0.9328`) | `0.2086` | `20/20` | `1.91e-6` |
| `V1` `AAAA_std − AAAA_omit` (Hz) | `+5.0260` (`1.1130`) | `0.2489` | `20/20` | `1.91e-6` |
| `id_flip` `AAAA_omit − AAAB_omit` (Hz) | `+26.3542` (`16.3487`) | `3.6557` | `19/20` | `1.14e-5` |
| `PFC` `AAAA_omit − C0_AAAA_omit` (Hz) | `+5.3038` (`5.2826`) | `1.1812` | `17/20` | `7.25e-5` |
| `PFC` `AAAB_omit − C0_AAAB_omit` (Hz) | `+3.9149` (`4.4564`) | `0.9965` | `15/20` | `3.36e-4` |
| `id_flip` `Full − C0` (Hz) | `+29.6354` (`15.5333`) | `3.4733` | `19/20` | `5.72e-6` |
| `R4` compat `V1 dev − std` (Hz) | `+1.5451` (`0.9339`) | `0.2088` | `19/20` | `9.54e-6` |
| `R4` compat `PFC dev − std` (Hz) | `+2.3785` (`1.4775`) | `0.3304` | `20/20` | `1.91e-6` |
| `R4` compat `PFC dev − std` (lag-aligned, Hz) | `+4.5312` (`1.5280`) | `0.3417` | `20/20` | `1.91e-6` |
| `ephaptic` `PFC AAAA_omit (α=0.02 − 0.0)` (Hz) | `+4.1840` (`6.1085`) | `1.3659` | `15/20` | `7.29e-3` |
| `ephaptic` `PFC AAA__std (α=0.02 − 0.0)` (Hz) | `+5.0174` (`4.5443`) | `1.0161` | `18/20` | `1.43e-4` |

## 4. Current Proportionality, Transparency Diagnostics, and Preserved Nulls

- **Realized omission current (`g_om_pA = 600.0`, `stim_pA = 220.0`, `g_ctx_pA = 640.0`):** `AAAA_omit` `I_om[A]` mean `145.61 pA` (peak `240.37 pA`); `AAAB_omit` `I_om[B]` mean `131.85 pA` (peak `214.72 pA`).
- **Residual present-tone `e_om`:** `AAAA_std` `(0.0370, 0.0102)` (`< 0.05`), `AAAA_dev` `(0.0046, 0.0017)`, `NoStim` `(0.0000, 0.0000)`.
- **Legacy uniform `[807, 815)` summary (`unshifted_807_815_summary`):** `p_temp` `AAAA_omit = 0.4606`, `AAAB_omit = 0.4979`; `PFC AO−NS = +3.1771 Hz` (`15/20`, `p_sf = 0.00373`), `BO−NS = +1.8403 Hz` (`12/20`, `p_sf = 0.0137`); `V1 dev−AO = +1.7274 Hz` (`18/20`, `p_sf = 4.20e-5`), `std−AO = +1.5972 Hz` (`19/20`, `p_sf = 3.81e-6`).
- **Preserved un-gated boundary control (`AAA__std`):** `PFC` `AAAA_omit − AAA__std = +1.9097 Hz` (`12/20`, `p_sf = 0.1547`), with `AAA__std` `p_temp = 0.5900` and `id_bias = +6.927 Hz` — consistent with `Lite R5 v9`, `Mid R5 v2`, `Large R5 v1`, and `Extra R5 v1`.
- **Ephaptic omission ablation (replicated across two independent `n = 20` cohorts):** `Extra R5 v2` confirms positive ephaptic modulation on both `AAAA_omit` (`+4.1840 Hz`, `15/20`, `p_sf = 7.29e-3`, replicating `v1`'s `+4.7135 Hz`) and `AAA__std` (`+5.0174 Hz`, `18/20`, `p_sf = 1.43e-4`, replicating `v1`'s `+4.6094 Hz`).

## 5. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/extra_r5_v2_v0_schematic.png`](figures/extra_r5_v2_v0_schematic.png) — 10-area `S/M/D` schematic (Tol wine `#882255` for `TE`, `kappa_osc=0.85, om_lag=2 (40 ms), om_win=R2-lag(off=4), c_ent(0.10,0.05), max_t=30.6 s`) and block-diagonal ephaptic kernel (`0 cross-area / 7820 pairs`).
- **V1:** [`figures/extra_r5_v2_v1_spont_raster.png`](figures/extra_r5_v2_v1_spont_raster.png) — 1.0 s spontaneous 10-area raster (`seed = 17411`, `max = 13.0 Hz`, `v_corr = 0.3591`).
- **V2:** [`figures/extra_r5_v2_v2_closed_loop.png`](figures/extra_r5_v2_v2_closed_loop.png) — Continuous closed-loop OGLO traces (`seed = 17411`, `kp = 320`, `mg = 0.20`, `aborts = 0`, `pad = 28`): `p_temp` stays identically `0.00` throughout ITI/acquisition (`0..9.5 s`) and on `NoStim`.
- **V3:** [`figures/extra_r5_v2_v3_atlas.png`](figures/extra_r5_v2_v3_atlas.png) — Multi-seed 10-area OGLO atlas (`passed = True`, `seeds = 17411..17430`, `n = 20`): near-zero `Jitter`/`Co-omit`/`NoStim` tempo expectation vs strong `AAAA_omit`/`AAAB_omit`, omission vs control elevation, and symmetric `+15.68 / -10.68 Hz` identity flip collapsing near `0 Hz` under `C0`.

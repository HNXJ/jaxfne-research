# Synthesis: Tier 4 `Extra` — Rung 4 `v1` (`fixation glo`, 10 Areas, `N = 450`, `n = 10`) — `PARTIAL_NEGATIVE`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`5/6` top-level gates / `9/10` gate keys `PASS`**; **`ER4-G2..G6` ALL `PASS`**, **`0/210` main + `0/8` `dt = 0.05 ms` aborts**, `all_finite = True`, `NO_NONFINITE`, `leak = 0.0`, `repeat_max = 0.0`; **sole miss: `ER4-G1`** because `full` `4` conditions + `no_stim_full` each recorded `n_completed = 9/10, n_psth_complete = 9/10` with `0` aborts (`205/210` main trials completed); separate spent-seed duration diagnostic `diag-extra-r4-dur` on `[17161..17170]` confirmed `seed 17167` hit `max_total_s = 23.60 s` by `0.14 s` (`23.74 s`, `0` aborts))  
**Pre-exec freeze SHA:** `82ff7313881c614cc80e7ab98c57ae83fa25022a`  
**Parent seals:** `Extra R1 v2` (`7f4cb6d5`) · `Extra R2 v1` (`3950cd95`) · `Extra R3 v3` (`90ff87f9`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r4_glo_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r4_glo_v1.json) (`elapsed_s = 1054.5 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R4_DEV_SEEDS_10 = [17161..17170]` (`dt = 0.05 ms` on `[17161, 17162]`; locked confirmatory `[17127..17134]` untouched)  
**Configuration:** `kp_sens_pA = 320.0`, `motor_gain = 0.20`, `e_lag_steps = 4` (`80 ms`, `[80, 240) ms`), `max_total_s = 23.6 s` (`active_duration_s = 16.6 s + 7.0 s` acquisition margin), all `LiteR4Params` GLO/sSTD defaults unchanged.  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

| Gate Key | Result | Evidence |
|---|---|---|
| **`ER4-G1_parity_psth_aborts_and_zero_leak`** | **`FAIL`** | `alpha=0` & `w_scale=1` parity `True`, `eph_cross_area_edges = 0`, `total_aborts = 0`, `max_pre_p4_leak_hz = 0.0`, **but `all_psth_complete = False`** (`full` `AAAA_std/dev`, `AAAB_std/dev`, and `no_stim_full` each `n_completed = 9/10, n_psth_complete = 9/10` with `0` aborts; `c0_no_ctx`, `no_std`, `no_fb`, `full_alpha000` all `10/10`) |
| `ER4-G2_admissibility_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, `max_cell_rate = 13.17 Hz` (`full`) / `13.26 Hz` (`no_fb`) / `13.31 Hz` (`no_stim_full`, global max), `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `E ∈ [4.48, 5.71] Hz`, `PV ∈ [7.25, 9.38] Hz`, `NoStim |drift_e| ∈ [0.073, 0.202] Hz`, `NoStim yhat_p4 = 0.0000 / 0.0000` (full-trial `max_yhat = 0.2423`) |
| `ER4-G3_continuous_16s_fixation` | **`PASS`** | `full` all `4` conds & `no_stim_full` `n_completed = 9/10` (`>= 9/10`), `active_err = 0.1699–0.1909` (`full`) / `0.1449` (`NoStim`) `< 0.50` |
| `ER4-G4_glo_dissociation_and_necessity` | **`PASS`** | Composite (`ER4-G4a and ER4-G4b and ER4-G4c and ER4-G4d`): `True` |
| `ER4-G4a_context_yhat_dissociation` | **`PASS`** | `yhat_A = +0.5305` (`SE = 0.0468`, `10/10`, `p_sf = 0.001953`); `yhat_B = +0.5145` (`SE = 0.0543`, `10/10`, `p_sf = 0.001953`) |
| `ER4-G4b_local_oddball_and_sstd` | **`PASS`** | `V1 LO_mean = +1.979 Hz` (`SE = 0.306`, `9/10`, `p_sf = 0.003906`); `V1 LO(Full − NoSTD) = +1.788 Hz` (`SE = 0.301`, `9/10`, `p_sf = 0.003906`) |
| `ER4-G4c_global_oddball_and_ctx` | **`PASS`** | `PFC GO_mean = +1.519 Hz` (`SE = 0.164`, `10/10`, `p_sf = 0.001953`); `GO_on_B = +2.378 Hz` (`p_sf = 0.003906`); `PFC GO(Full − C0) = +1.641 Hz` (`SE = 0.291`, `10/10`, `p_sf = 0.001953`) |
| `ER4-G4d_surprise_current_dissociation` | **`PASS`** | **Gated `[80, 240) ms` (`lag=4`):** `e_B = +0.1985` (`SE = 0.0218`, `10/10`, `p_sf = 0.001953`); `e_A = +0.0917` (`SE = 0.0111`, `10/10`, `p_sf = 0.001953`). **Unshifted `[0, 160) ms`:** `e_B = +0.0723` (`10/10`, `p_sf = 0.001953`), `e_A = +0.0015` (`4/10`, `p_sf = 0.4375`) |
| `ER4-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17161, 17162]`): `8/8` completed, `0` aborts, finite, `max_rate = 12.34 Hz`, `LO_v1 = +1.302 Hz`, `GO_pfc = +2.257 Hz`; repeat `max_rel_diff = 0.0` |
| `ER4-G6_visualizations_generated` | **`PASS`** | `4/4` relative-path `V0–V3` PNGs saved and visually inspected (`passed = False, kp = 320, mg = 0.20, e_lag=80 ms` in `V3` suptitle) |

*H3 arithmetic reconciliation:* Top-level gates `ER4-G1..G6` = **`5/6` PASS**. All `10` gate keys = **`9/10` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `205/210` main trials completed (`5` timeout-incomplete trials, `0` aborts); `8/8` `dt = 0.05 ms` trials completed (`0` aborts). `0` `NaN`/`Infinity` entries (`NO_NONFINITE`).

---

## 2. 10-Area Local–Global Dissociation (`Full`, `n = 10`, Unshifted `ev_p4_hz`)

- **`Hierarchy × Oddball` interaction** `(GO_PFC − GO_V1) − (LO_PFC − LO_V1)` (serialized in `.arms.full.contrasts.hierarchy_x_oddball`): **`+1.684 Hz`** (`SE = 0.600`, `CI95 = [+0.326, +3.042]`, `p_sf = 0.013672`; subtracting 3-dp rounded area means `(1.519 − 0.313) − (1.502 − 1.979)` gives `+1.683 Hz`, differing by `0.001 Hz` from rounding only).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| `V1` | `+1.979` (`0.306`, `9/10`, `0.00391`) | `+0.313` (`0.250`, `7/10`, `0.25781`) | `-0.035` (`0.92578`) | `+0.660` (`0.28125`) |
| `V2` | `+1.918` (`0.393`, `9/10`, `0.00391`) | `+0.425` (`0.335`, `5/10`, `0.28125`) | `+0.069` (`0.87500`) | `+0.781` (`0.37500`) |
| `V4` | `+1.953` (`0.343`, `9/10`, `0.00391`) | `+0.391` (`0.301`, `6/10`, `0.28125`) | `+0.365` (`0.37500`) | `+0.417` (`0.65625`) |
| `MT` | `+2.101` (`0.299`, `9/10`, `0.00391`) | `+0.451` (`0.310`, `6/10`, `0.17969`) | `+0.677` (`0.07422`) | `+0.226` (`0.79688`) |
| `TEO` | `+2.144` (`0.305`, `10/10`, `0.00195`) | `+0.738` (`0.247`, `6/10`, `0.03125`) | `+1.111` (`0.05469`) | `+0.365` (`0.64062`) |
| `TE` | `+1.467` (`0.203`, `10/10`, `0.00195`) | `+0.998` (`0.148`, `9/10`, `0.00391`) | `+1.892` (`0.01758`) | `+0.104` (`0.90625`) |
| `LIP` | `+0.825` (`0.176`, `9/10`, `0.00781`) | `+0.755` (`0.228`, `7/10`, `0.01563`) | `+1.510` (`0.04297`) | `+0.000` (`1.00000`) |
| `7A` | `+0.460` (`0.171`, `7/10`, `0.03125`) | `+0.564` (`0.131`, `10/10`, `0.00781`) | `+0.955` (`0.03711`) | `+0.174` (`0.50000`) |
| `FEF` | `+0.486` (`0.257`, `7/10`, `0.11719`) | `+0.608` (`0.158`, `7/10`, `0.01563`) | `+0.938` (`0.06641`) | `+0.278` (`0.46875`) |
| `PFC` | `+1.502` (`0.371`, `8/10`, `0.00781`) | **`+1.519`** (`0.164`, `10/10`, `0.00195`) | **`+2.378`** (`0.00391`) | `+0.660` (`0.24023`) |

---

## 3. Causal Ablations, Diagnosis of `ER4-G1` & Preserved Findings

- **STD necessity:** `V1 LO(Full − NoSTD) = +1.788 Hz` (`SE = 0.301`, `9/10`, `p_sf = 0.003906`).
- **Context necessity:** `PFC GO(Full − C0) = +1.641 Hz` (`SE = 0.291`, `10/10`, `p_sf = 0.001953`).
- **Top-down feedback ablation (unresolved, matching `Lite`/`Mid`/`Large R4`):** `V4 GO(Full − NoFB) = +0.000 Hz` (`SE = 0.320`, `6/10`, `p_sf = 1.0`); `PFC GO(Full − NoFB) = -0.035 Hz` (`SE = 0.312`, `3/10`, `p_sf = 0.919922`).
- **Ephaptic active-error ablation (non-gating):** `active_err(Full − α=0)` on `AAAA_dev` = `+0.0376` (`SE = 0.0075`, `9/10`, `p_sf = 0.005859`).
- **Why `ER4-G1` failed (zero aborts, pure acquisition-timeout margin):** The `v1` receipt stores condition-level completion counts (`full` `4` conds and `no_stim_full` each `n_completed = 9/10, n_psth_complete = 9/10, total_aborts = 0`). A separate post-hoc duration diagnostic on spent `[17161..17170]` (`diag-extra-r4-dur`, `76.7 s`) measured `NoStim` durations of `20.64–22.24 s` on `9/10` seeds while **`seed 17167` hit `max_total_s = 23.60 s` by `0.14 s` (`ext_duration_s = 23.74 s`, `ext_completed = True`, `ext_psth_complete = True`, `ext_aborted = 0` under extended timeout)**. Under `motor_gain = 0.20`, initial `|p| = 3.5 -> 1.0` acquisition takes `~5.0–7.2 s` (visible in `V2` Panel 1 at `t = 5.0 s`), leaving insufficient margin inside `max_total_s = active_duration_s + 7.0 = 23.6 s`.
- **Conduction-lag alignment verified:** Unshifted `[0, 160) ms` gave `e_B = +0.0723` (`< 0.15`) and `e_A = +0.0015` (`p_sf = 0.4375`), whereas lag-aligned `[80, 240) ms` (`e_lag_steps = 4 == EXTRA_R3_AREA_LAG_STEPS["PFC"]`) cleared `ER4-G4d` decisively (`e_B = +0.1985`, `e_A = +0.0917`, both `10/10`, `p_sf = 0.001953`).
- **Boundary & preservation:** Preserved immutably as `PARTIAL_NEGATIVE`. Next step: execute `Extra R4 v2` with one pure non-biological operational-budget delta (`max_total_s = active_duration_s + 14.0 = 30.6 s`, `> 6.8 s` headroom above `23.74 s`; zero circuit/controller/synaptic/gate changes) on fresh disjoint overflow seeds `[17351..17360]`.

---

## 4. Visualizations

- `V0`: [`figures/extra_r4_v0_schematic.png`](figures/extra_r4_v0_schematic.png) *(note: minor cosmetic label `e_prev (g_fb=0.25)` sits close under orange `PFC`; will raise `xytext` in `v2`)*
- `V1`: [`figures/extra_r4_v1_spont_raster.png`](figures/extra_r4_v1_spont_raster.png) *(spontaneous 1.0 s travelling-wave raster, `seed=17161`, `max = 14.0 Hz`, `v_corr = 0.3907`)*
- `V2`: [`figures/extra_r4_v2_closed_loop.png`](figures/extra_r4_v2_closed_loop.png) *(shows `~5.0 s` acquisition at `mg=0.20` leaving tight `23.6 s` margin; `aborts = 0`)*
- `V3`: [`figures/extra_r4_v3_atlas.png`](figures/extra_r4_v3_atlas.png) *(titled `passed = False, kp = 320, mg = 0.20, e_lag=80 ms, seeds = 17161..17170`; crisp, zero overlap/clipping)*

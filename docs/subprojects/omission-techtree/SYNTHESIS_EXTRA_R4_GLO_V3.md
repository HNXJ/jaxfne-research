# Synthesis: Tier 4 `Extra` — Rung 4 `v3` (`fixation glo`, `ev_area_lag_steps = R2`, `n = 10`) — `PARTIAL_NEGATIVE`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`5/6` top-level gates / `8/10` gate keys `PASS`**; **`ER4-G1..G3, G4a, G4b, G4c, G5, G6` ALL `PASS`**, **`210/210` main + `8/8` `dt = 0.05 ms` completed, `0/218` aborts**, `NO_NONFINITE`, `leak = 0.0`, `repeat_max = 0.0`, **`H×O = +2.188 Hz, SE = 0.255, p_sf = 0.001953`**, **`PFC GO_mean = +3.003 Hz [10/10]`, `GO_on_B = +5.608 Hz [10/10]`, `Full − C0 = +2.240 Hz [9/10, p_sf = 0.005859]`**, **`e_B = +0.2938 [10/10, p_sf = 0.001953]`**; **sole miss: `ER4-G4d`** [and composite `ER4-G4`]: `e_A = +0.0480` [`SE = 0.0307`, `8/10`, `p_sf = 0.144531`], missing both `> 0.05` [by `0.0020`] and `p_sf < 0.05`, vs `+0.0917` in `v1` and `+0.0839` in `v2` — mean across `30` independent seeds = **`+0.0745`**)  
**Pre-exec freeze SHA:** `7dd595f1bc3733ba3e89b8067e265099c3b965f6`  
**Parent seals:** `Extra R4 v1` (`aee68dc0`, `PARTIAL_NEGATIVE`, `9/10`) · `Extra R4 v2` (`bc3f54ed`, `PARTIAL_NEGATIVE`, `8/10`) · `Extra R2 v1` (`3950cd95`) · `Extra R3 v3` (`90ff87f9`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r4_glo_v3.json`](../../../works/fixation-oglo/data/techtree_extra_r4_glo_v3.json) (`elapsed_s = 1070.2 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R4_V3_DEV_SEEDS_10 = [17361..17370]` (`dt = 0.05 ms` on `[17361, 17362]`; locked confirmatory `[17127..17134]` untouched)  
**Single principal delta vs `v2` (`bc3f54ed`):** `ev_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS` (derived a priori from `Extra R2 v1` `t20` latencies; zero model, parameter, timeout, or threshold changes).  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

| Gate Key | Result | Evidence |
|---|---|---|
| `ER4-G1_parity_psth_aborts_and_zero_leak` | **`PASS`** | **`210/210` main completed, `all_psth_complete = True`, `total_aborts = 0`**, `alpha=0` & `w_scale=1` parity `True`, `eph_cross_area_edges = 0`, `max_pre_p4_leak_hz = 0.0` |
| `ER4-G2_admissibility_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, global `max_cell_rate = 13.48 Hz` (`no_stim_full`), `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `E ∈ [4.52, 5.78] Hz`, `PV ∈ [7.29, 9.37] Hz`, `NoStim |drift_e| ∈ [0.002, 0.026] Hz`, `NoStim yhat_p4 = 0.0000 / 0.0000` (full-trial `max_yhat = 0.1706`) |
| `ER4-G3_continuous_16s_fixation` | **`PASS`** | `full` all `4` conds & `no_stim_full` `n_completed = 10/10`, `active_err = 0.1778–0.1816` (`full`) / `0.1382` (`NoStim`) `< 0.50` |
| **`ER4-G4_glo_dissociation_and_necessity`** | **`FAIL`** | Composite (`G4a and G4b and G4c and G4d`): `False` (solely `ER4-G4d` `e_A`) |
| `ER4-G4a_context_yhat_dissociation` | **`PASS`** | `yhat_A = +0.5061` (`SE = 0.0484`, `10/10`, `p_sf = 0.001953`); `yhat_B = +0.5156` (`SE = 0.0534`, `10/10`, `p_sf = 0.001953`) |
| `ER4-G4b_local_oddball_and_sstd` | **`PASS`** | `V1 LO_mean = +1.458 Hz` (`SE = 0.210`, `10/10`, `p_sf = 0.001953`); `V1 LO(Full − NoSTD) = +1.450 Hz` (`SE = 0.203`, `10/10`, `p_sf = 0.001953`) |
| `ER4-G4c_global_oddball_and_ctx` | **`PASS`** | **Lag-aligned `[80, 240) ms`:** `PFC GO_mean = +3.003 Hz` (`10/10`, `p_sf = 0.001953`); `GO_on_B = +5.608 Hz` (`10/10`, `p_sf = 0.001953`); `Full − C0 = +2.240 Hz` (`9/10`, `p_sf = 0.005859`). **Unshifted `[0, 160) ms`:** `GO_mean = +1.424 Hz` (`9/10`, `p_sf = 0.003906`), `GO_on_B = +2.865 Hz`, `C0 = +0.321 Hz`, `Full − C0 = +1.102 Hz` (`9/10`, `p_sf = 0.003906`) |
| **`ER4-G4d_surprise_current_dissociation`** | **`FAIL`** | **Gated `[80, 240) ms` (`lag=4`):** `e_B = +0.2938` (`SE = 0.0371`, `10/10`, `p_sf = 0.001953`, PASS); **`e_A = +0.0480`** (`SE = 0.0307`, `8/10`, `min = -0.1420`, `p_sf = 0.144531`, **FAIL** `> 0.05` & `p_sf < 0.05`). **Unshifted `[0, 160) ms`:** `e_B = +0.1257` (`10/10`, `p_sf = 0.001953`), `e_A = -0.0002` (`5/10`, `p_sf = 0.96875`) |
| `ER4-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17361, 17362]`): `8/8` completed, `0` aborts, finite, `max_rate = 12.79 Hz`, `LO_v1 = +1.606 Hz`, `GO_pfc = +3.038 Hz`; repeat `max_rel_diff = 0.0` |
| `ER4-G6_visualizations_generated` | **`PASS`** | `4/4` relative-path `V0–V3` PNGs saved and visually inspected (`passed = False, kp = 320, mg = 0.20, e_lag=80 ms, ev_lag=R2` in `V3` suptitle; zero clipping/overlap) |

*H3 arithmetic reconciliation:* Top-level gates `ER4-G1..G6` = **`5/6` PASS** (`ER4-G4` composite `False`). All `10` gate keys = **`8/10` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `210/210` main trials + `8/8` `dt = 0.05 ms` trials completed (`0` aborts). `0` `NaN`/`Infinity` entries (`NO_NONFINITE`).

---

## 2. 10-Area Local–Global Dissociation (`Full`, `n = 10`, `ev_area_lag_steps = R2`)

- **`Hierarchy × Oddball` interaction** (`.arms.full.hierarchy_x_oddball`): **`+2.188 Hz`** (`SE = 0.255`, `CI95 = [+1.610, +2.765]`, `p_sf = 0.001953`).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| `V1` | `+1.458` (`0.210`, `10/10`, `0.00195`) | `+0.069` (`0.302`, `4/10`, `0.83984`) | `+0.556` (`0.10156`) | `-0.417` (`0.46484`) |
| `V2` | `+1.441` (`0.237`, `9/10`, `0.00391`) | `+0.243` (`0.375`, `4/10`, `0.56250`) | `+0.868` (`0.07031`) | `-0.382` (`0.60938`) |
| `V4` | `+1.345` (`0.181`, `9/10`, `0.00391`) | `+0.252` (`0.335`, `5/10`, `0.50000`) | `+0.972` (`0.03906`) | `-0.469` (`0.51563`) |
| `MT` | `+1.493` (`0.237`, `9/10`, `0.00391`) | `+0.295` (`0.318`, `5/10`, `0.42188`) | `+1.059` (`0.03516`) | `-0.469` (`0.50781`) |
| `TEO` | `+1.415` (`0.202`, `9/10`, `0.00391`) | `+0.200` (`0.320`, `5/10`, `0.57031`) | `+1.042` (`0.03516`) | `-0.642` (`0.35742`) |
| `TE` | `+1.424` (`0.233`, `9/10`, `0.00391`) | `+0.295` (`0.304`, `5/10`, `0.39063`) | `+1.163` (`0.03516`) | `-0.573` (`0.37500`) |
| `LIP` | `+1.406` (`0.234`, `9/10`, `0.00391`) | `+0.052` (`0.360`, `4/10`, `0.94531`) | `+0.868` (`0.07617`) | `-0.764` (`0.29688`) |
| `7A` | `+1.276` (`0.265`, `9/10`, `0.00781`) | `+0.286` (`0.339`, `5/10`, `0.46875`) | `+1.215` (`0.01953`) | `-0.642` (`0.28125`) |
| `FEF` | `+1.432` (`0.357`, `9/10`, `0.00586`) | `-0.095` (`0.375`, `4/10`, `0.80859`) | `+0.573` (`0.16602`) | `-0.764` (`0.24219`) |
| `PFC` | **`+2.205`** (`0.324`, `9/10`, `0.00391`) | **`+3.003`** (`0.532`, `10/10`, `0.00195`) | **`+5.608`** (`0.00195`) | `+0.399` (`0.65625`) |

---

## 3. Causal Ablations, `e_A` Variance Across `v1–v3` & Next Step

- **STD necessity:** `V1 LO(Full − NoSTD) = +1.450 Hz` (`SE = 0.203`, `10/10`, `p_sf = 0.001953`; `NoSTD V1 LO = +0.009 Hz`).
- **Context necessity:** `PFC GO(Full − C0) = +2.240 Hz` (`SE = 0.554`, `9/10`, `p_sf = 0.005859`; `C0 PFC GO = +0.764 Hz`).
- **Top-down feedback ablation (unresolved):** `V4 GO(Full − NoFB) = -0.217 Hz` (`SE = 0.403`, `5/10`, `p_sf = 0.609375`); `PFC GO(Full − NoFB) = +1.085 Hz` (`SE = 0.693`, `8/10`, `p_sf = 0.15625`).
- **Ephaptic active-error ablation (non-gating):** `active_err(Full − α=0)` on `AAAA_dev` = `+0.0208` (`SE = 0.0123`, `6/10`, `p_sf = 0.128906`).
- **Exact `e_A` cross-cohort comparison (`30` independent fresh seeds, same `kp=320, mg=0.20, e_lag=4`; note `v3` differed in `ev_area_lag_steps`, which only shifts `ev_p4_hz` and does not affect `e_p4`):**
  - `v1` (`[17161..17170]`): `e_A = +0.0917` (`10/10`, `p_sf = 0.001953`).
  - `v2` (`[17351..17360]`): `e_A = +0.0839` (`10/10`, `p_sf = 0.001953`).
  - `v3` (`[17361..17370]`): `e_A = +0.0480` (`8/10`, `min = -0.1420`, `p_sf = 0.144531`) — fails both `> 0.05` and `p_sf < 0.05` (`INFERRED` from summary stats: omitting `min = -0.1420` raises the 9-seed mean to `+0.0691`; per-seed array not serialized).
  - Descriptive 3-cohort mean across `n = 30` independent seeds: **`+0.0745`** (`+49.1%` above `0.05`).
- **Boundary & preservation:** Preserved immutably as `PARTIAL_NEGATIVE` (zero threshold relaxation). Next step: hand back via `enter_plan_mode` to approve **`Extra R4 v4` power-only replication (`n = 10 -> 20` fresh overflow seeds `[17371..17390]`)** with zero model, parameter, lag, or gate changes (exact precedent: `Large R6 v5` `n = 20 -> 40`).

---

## 4. Visualizations

- `V0`: [`figures/extra_r4_v3_v0_schematic.png`](figures/extra_r4_v3_v0_schematic.png) *(both `A:(0,1)/B:(2,3) / +220 pA` and `e_prev (g_fb=0.25)` cleanly clear `V1` `S` and `PFC`; Tol wine `#882255` for `TE`)*
- `V1`: [`figures/extra_r4_v3_v1_spont_raster.png`](figures/extra_r4_v3_v1_spont_raster.png) *(`seed=17361`, `max = 14.0 Hz`, `v_corr = 0.3313`)*
- `V2`: [`figures/extra_r4_v3_v2_closed_loop.png`](figures/extra_r4_v3_v2_closed_loop.png) *(`aborts = 0`, `~3.2 s` acquisition)*
- `V3`: [`figures/extra_r4_v3_v3_atlas.png`](figures/extra_r4_v3_v3_atlas.png) *(titled `passed = False, kp = 320, mg = 0.20, e_lag=80 ms, ev_lag=R2, seeds = 17361..17370`; crisp textbook hierarchical profile in Panel B)*

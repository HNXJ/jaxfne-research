# Synthesis: Tier 4 `Extra` — Rung 4 `v2` (`fixation glo`, `max_total_s = 30.6 s`, `n = 10`) — `PARTIAL_NEGATIVE`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`5/6` top-level gates / `8/10` gate keys `PASS`**; **`ER4-G1` NOW `PASS`**, **`0/210` main + `0/8` `dt = 0.05 ms` aborts**, **`210/210` main + `8/8` `dt = 0.05 ms` completed**, `all_finite = True`, `NO_NONFINITE`, `leak = 0.0`, `repeat_max = 0.0`; **sole miss: `ER4-G4c`** [and composite `ER4-G4`]: `PFC GO(Full − C0) = +0.686 Hz, SE = 0.380, 7/10, p_sf = 0.125`, below `> 0.8 Hz` & `p_sf < 0.05`, while `PFC GO_mean = +1.424 Hz` [`9/10`, `p_sf = 0.003906`] and `GO_on_B = +2.708 Hz` [`9/10`, `p_sf = 0.003906`] both pass)  
**Pre-exec freeze SHA:** `ac44c8b04293bad9df811243cd91770b728f3a53`  
**Parent seals:** `Extra R4 v1` (`aee68dc0`, `PARTIAL_NEGATIVE`, `9/10` gate keys, preserved immutably) · `Extra R3 v3` (`90ff87f9`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r4_glo_v2.json`](../../../works/fixation-oglo/data/techtree_extra_r4_glo_v2.json) (`elapsed_s = 1062.5 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R4_V2_DEV_SEEDS_10 = [17351..17360]` (`dt = 0.05 ms` on `[17351, 17352]`; locked confirmatory `[17127..17134]` untouched)  
**Single principal delta vs `v1` (`aee68dc0`):** `acq_margin_s: 7.0 -> 14.0 s` (`max_total_s: 23.6 -> 30.6 s`, zero neural/circuit/controller/gate changes).  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

| Gate Key | Result | Evidence |
|---|---|---|
| `ER4-G1_parity_psth_aborts_and_zero_leak` | **`PASS`** | **`210/210` main completed, `all_psth_complete = True`, `total_aborts = 0`**, `alpha=0` & `w_scale=1` parity `True`, `eph_cross_area_edges = 0`, `max_pre_p4_leak_hz = 0.0` |
| `ER4-G2_admissibility_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, global `max_cell_rate = 13.26 Hz` (`no_stim_full`), `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `E ∈ [4.53, 5.74] Hz`, `PV ∈ [7.29, 9.42] Hz`, `NoStim |drift_e| ∈ [0.015, 0.117] Hz`, `NoStim yhat_p4 = 0.0000 / 0.0000` (full-trial `max_yhat = 0.0625`) |
| `ER4-G3_continuous_16s_fixation` | **`PASS`** | `full` all `4` conds & `no_stim_full` `n_completed = 10/10`, `active_err = 0.1715–0.2018` (`full`) / `0.1313` (`NoStim`) `< 0.50` |
| **`ER4-G4_glo_dissociation_and_necessity`** | **`FAIL`** | Composite (`G4a and G4b and G4c and G4d`): `False` (due to `ER4-G4c`) |
| `ER4-G4a_context_yhat_dissociation` | **`PASS`** | `yhat_A = +0.4721` (`SE = 0.0460`, `10/10`, `p_sf = 0.001953`); `yhat_B = +0.5170` (`SE = 0.0421`, `10/10`, `p_sf = 0.001953`) |
| `ER4-G4b_local_oddball_and_sstd` | **`PASS`** | `V1 LO_mean = +1.380 Hz` (`SE = 0.241`, `10/10`, `p_sf = 0.001953`); `V1 LO(Full − NoSTD) = +1.155 Hz` (`SE = 0.346`, `8/10`, `p_sf = 0.011719`) |
| **`ER4-G4c_global_oddball_and_ctx`** | **`FAIL`** | `PFC GO_mean = +1.424 Hz` (`9/10`, `p_sf = 0.003906`, PASS); `GO_on_B = +2.708 Hz` (`9/10`, `p_sf = 0.003906`, PASS); **`PFC GO(Full − C0) = +0.686 Hz`** (`SE = 0.380`, `7/10`, `p_sf = 0.125`, **FAIL** `> 0.8` & `p_sf < 0.05`) |
| `ER4-G4d_surprise_current_dissociation` | **`PASS`** | **Gated `[80, 240) ms` (`lag=4`):** `e_B = +0.1632` (`SE = 0.0407`, `p_sf = 0.007813`); `e_A = +0.0839` (`SE = 0.0141`, `p_sf = 0.001953`). **Unshifted `[0, 160) ms`:** `e_B = +0.0967` (`9/10`, `p_sf = 0.003906`), `e_A = +0.0125` (`3/10`, `p_sf = 0.25`) |
| `ER4-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17351, 17352]`): `8/8` completed, `0` aborts, finite, `max_rate = 12.69 Hz`, `LO_v1 = +0.868 Hz`, `GO_pfc = +0.043 Hz`; repeat `max_rel_diff = 0.0` |
| `ER4-G6_visualizations_generated` | **`PASS`** | `4/4` relative-path `V0–V3` PNGs saved and visually inspected (`passed = False` in `V3` suptitle; `V0` `e_prev` arrow cleanly clears `PFC`) |

*H3 arithmetic reconciliation:* Top-level gates `ER4-G1..G6` = **`5/6` PASS** (`ER4-G4` composite `False`). All `10` gate keys = **`8/10` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `210/210` main trials + `8/8` `dt = 0.05 ms` trials completed (`0` aborts). `0` `NaN`/`Infinity` entries (`NO_NONFINITE`).

---

## 2. 10-Area Local–Global Dissociation (`Full`, `n = 10`, Unshifted `ev_p4_hz`)

- **`Hierarchy × Oddball` interaction** (`.arms.full.hierarchy_x_oddball`): **`+1.389 Hz`** (`SE = 0.439`, `CI95 = [+0.395, +2.382]`, `p_sf = 0.017578`).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| `V1` | `+1.380` (`0.241`, `10/10`, `0.00195`) | `+0.321` (`0.101`, `9/10`, `0.01563`) | `+0.816` (`0.03125`) | `-0.174` (`0.66406`) |
| `V2` | `+1.189` (`0.207`, `9/10`, `0.00391`) | `+0.304` (`0.124`, `4/10`, `0.12500`) | `+1.111` (`0.05469`) | `-0.503` (`0.40625`) |
| `V4` | `+1.267` (`0.234`, `9/10`, `0.00391`) | `+0.295` (`0.192`, `6/10`, `0.18750`) | `+0.937` (`0.10938`) | `-0.347` (`0.60156`) |
| `MT` | `+1.623` (`0.218`, `10/10`, `0.00195`) | `+0.530` (`0.255`, `7/10`, `0.12109`) | `+0.903` (`0.06250`) | `+0.156` (`0.90625`) |
| `TEO` | `+1.432` (`0.210`, `10/10`, `0.00195`) | `+0.477` (`0.228`, `8/10`, `0.07031`) | `+1.198` (`0.01563`) | `-0.243` (`0.68750`) |
| `TE` | `+0.825` (`0.220`, `8/10`, `0.01172`) | `+0.651` (`0.257`, `8/10`, `0.05078`) | `+1.146` (`0.03125`) | `+0.156` (`0.81250`) |
| `LIP` | `+0.807` (`0.241`, `8/10`, `0.00781`) | `+0.755` (`0.259`, `7/10`, `0.02344`) | `+1.094` (`0.03125`) | `+0.417` (`0.50000`) |
| `7A` | `+0.356` (`0.316`, `6/10`, `0.32422`) | `+0.200` (`0.201`, `6/10`, `0.39063`) | `+0.035` (`1.00000`) | `+0.365` (`0.50000`) |
| `FEF` | `+0.330` (`0.398`, `6/10`, `0.45313`) | `-0.069` (`0.126`, `4/10`, `0.68750`) | `-0.191` (`0.65625`) | `+0.052` (`1.00000`) |
| `PFC` | `+1.094` (`0.364`, `9/10`, `0.01172`) | **`+1.424`** (`0.333`, `9/10`, `0.00391`) | **`+2.708`** (`0.00391`) | `+0.139` (`0.83594`) |

---

## 3. Causal Ablations & Mechanistic Diagnosis of `ER4-G4c`

- **STD necessity:** `V1 LO(Full − NoSTD) = +1.155 Hz` (`SE = 0.346`, `8/10`, `p_sf = 0.011719`; `NoSTD V1 LO = +0.226 Hz`).
- **Context necessity (`ER4-G4c` miss):** `PFC GO(Full − C0) = +0.686 Hz` (`SE = 0.380`, `7/10`, `p_sf = 0.125`; `C0 PFC GO = +0.738 Hz`, vs `-0.122 Hz` in `v1`).
- **Top-down feedback ablation (unresolved):** `V4 GO(Full − NoFB) = +0.156 Hz` (`SE = 0.385`, `5/10`, `p_sf = 0.742188`); `PFC GO(Full − NoFB) = +0.191 Hz` (`SE = 0.400`, `5/10`, `p_sf = 0.662109`).
- **Ephaptic active-error ablation (non-gating):** `active_err(Full − α=0)` on `AAAA_dev` = `+0.0145` (`SE = 0.0094`, `6/10`, `p_sf = 0.152344`).
- **Why `PFC GO(Full − C0)` is attenuated in 10-area `Extra`:** `ev_p4_hz` remained unshifted at **`[0, 160) ms`**, whereas `Extra R2 v1` measured `t20_PFC = 89.1 ms` (`4` steps = `80 ms`). Consequently, half of the `ev_p4_hz` readout window precedes `PFC` stimulus arrival, compressing both `Full PFC GO_mean` (`+1.519` in `v1`, `+1.424` in `v2`, vs `+2.700 Hz` in `Large R4 v2`) and `dt = 0.05` `go_mean_pfc_hz` (`+0.043 Hz`). The same latency gap compressed unshifted `e_p4` (`e_A = +0.0125, p_sf = 0.25`) relative to lag-aligned `[80, 240) ms` (`e_A = +0.0839, p_sf = 0.001953`).
- **Boundary & preservation:** Preserved immutably as `PARTIAL_NEGATIVE`. Requires a spent-seed PSTH lag diagnosis across `[17161..17170] + [17351..17360]` and re-plan before `Extra R4 v3`.

---

## 4. Visualizations

- `V0`: [`figures/extra_r4_v2_v0_schematic.png`](figures/extra_r4_v2_v0_schematic.png) *(`e_prev (g_fb=0.25)` now cleanly clears orange `PFC`; distinct Tol wine `#882255` for `TE`)*
- `V1`: [`figures/extra_r4_v2_v1_spont_raster.png`](figures/extra_r4_v2_v1_spont_raster.png) *(`seed=17351`, `max = 16.0 Hz`, `v_corr = 0.3269`)*
- `V2`: [`figures/extra_r4_v2_v2_closed_loop.png`](figures/extra_r4_v2_v2_closed_loop.png) *(`aborts = 0`, `~3.8 s` acquisition)*
- `V3`: [`figures/extra_r4_v2_v3_atlas.png`](figures/extra_r4_v2_v3_atlas.png) *(titled `passed = False, kp = 320, mg = 0.20, e_lag=80 ms, seeds = 17351..17360`; crisp, zero overlap/clipping)*

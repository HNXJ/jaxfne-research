# Synthesis: Tier 3 `Large` — Rung 4 `v2` (`fixation glo`, `e_lag_steps = 3`, `n = 10`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (**`6/6` top-level gates / `10/10` gate keys `PASS`**; **`0/210` main + `0/8` `dt=0.05` aborts**, `leak = 0.0`, **`yhat_A = +0.5723` (`10/10`)**, **`yhat_B = +0.5716` (`10/10`)**, **`V1 LO = +1.701 Hz` (`Full−NoSTD = +1.753 Hz`, `10/10`)**, **`PFC GO = +2.700 Hz` (`GO_on_B = +4.010 Hz`, `Full−C0 = +2.031 Hz`)**, **`e_B = +0.2060` (`[60, 220) ms`) and `+0.1607` unshifted (`[0, 160) ms`, `10/10`)**, `e_A = +0.1194` (`10/10`) and `+0.0755` unshifted (`10/10`), `H×O = +1.701 Hz` (`p_sf = 0.015625`), `repeat_max_rel_diff = 0.0`)  
**Pre-exec freeze SHA:** `16b40840` (`origin/dev`, independent pre-exec review `ACCEPT_WITH_NOTES 97/100`, all 3 spec P2 wording fixes applied before freeze)  
**Parent baseline:** `Large R4 v1` `PARTIAL_NEGATIVE` (`6404b4d5`, `5/6` / `8/10`, `0/218` aborts, `e_B = +0.1280 < 0.15`, preserved immutably)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r4_glo_v2.json`](../../../works/fixation-oglo/data/techtree_large_r4_glo_v2.json) (`elapsed_s = 826.04 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R4_V2_DEV_SEEDS_10 = [16361..16370]` (`dt=0.05 ms` on `[16361, 16362]`; locked confirmatory `[16127..16134]` untouched)  
**Single principal delta vs `v1` (`6404b4d5`):** **`e_lag_steps: 0 -> 3`** (`[60, 220) ms` = `LARGE_R3_AREA_LAG_STEPS["PFC"]`, exact unchanged `8`-step = `160 ms` width, zero model or circuit parameter changes; `ev_p4_hz` remains unshifted at `[0, 160) ms`).  
**Firewalls:** `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR4-G1..LR4-G6`, All 10 Keys, Exact Frozen `MR4` Thresholds)

| Gate Key | Result | Evidence |
|---|---|---|
| `LR4-G1_parity_psth_aborts_and_zero_leak` | **`PASS`** | `alpha=0` & `sSTD w_scale=1` parity `True`; `eph_cross_area_edges = 0`; `all_psth_complete = True`; **`total_aborts = 0`** (`per_arm_aborts`: all `6` entries `= 0`); `max_pre_p4_leak_hz = 0.0` |
| `LR4-G2_admissibility_bounds_and_stationarity` | **`PASS`** | `all_finite = True`; `E ∈ [4.36, 5.66] Hz`, `PV ∈ [7.39, 9.17] Hz`; `max_cell_rate = 12.98 Hz` (`NoStim`); `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`; `NoStim |drift_e| ∈ [0.0799, 0.1382] Hz`; `NoStim yhat_p4` `A = B = 0.0000` (full-trial `max_yhat = 0.0375`) |
| `LR4-G3_continuous_16s_fixation` | **`PASS`** | `10/10` completed in all `4` `full` conditions (`err ∈ [0.2312, 0.2445]`) and `no_stim_full` (`err = 0.1610`) |
| `LR4-G4_glo_dissociation_and_necessity` | **`PASS`** | Composite (`G4a and G4b and G4c and G4d`): `True` |
| `LR4-G4a_context_yhat_dissociation` | **`PASS`** | `yhat_A(AAAA−AAAB) = +0.5723` (`SE = 0.0376`, `10/10`, `p_sf = 0.001953`); `yhat_B(AAAB−AAAA) = +0.5716` (`SE = 0.0384`, `10/10`, `p_sf = 0.001953`) |
| `LR4-G4b_local_oddball_and_sstd` | **`PASS`** | `V1 LO_mean = +1.701 Hz` (`SE = 0.355`, `10/10`, `p_sf = 0.001953`); `V1 LO(Full−NoSTD) = +1.753 Hz` (`SE = 0.476`, `10/10`, `p_sf = 0.001953`) |
| `LR4-G4c_global_oddball_and_ctx` | **`PASS`** | `PFC GO_mean = +2.700 Hz` (`SE = 0.292`, `10/10`, `p_sf = 0.001953`); `PFC GO_on_B = +4.010 Hz` (`p_sf = 0.001953`); `PFC GO(Full−C0) = +2.031 Hz` (`SE = 0.395`, `9/10`, `p_sf = 0.003906`) |
| `LR4-G4d_surprise_current_dissociation` | **`PASS`** | **Gated `[60, 220) ms`:** `e_B(dev−std) = +0.2060` (`SE = 0.0371`, `9/10`, `p_sf = 0.003906`, `> 0.15`); `e_A(dev−std) = +0.1194` (`SE = 0.0201`, `10/10`, `p_sf = 0.001953`, `> 0.05`). **Unshifted `[0, 160) ms`:** `e_B = +0.1607` (`10/10`, `p_sf = 0.001953`); `e_A = +0.0755` (`10/10`, `p_sf = 0.001953`) |
| `LR4-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt=0.05 ms` (`[16361, 16362]`): `all_completed`, `0` aborts, `all_finite`, `max_rate = 12.21 Hz`, `LO_v1 = +2.648 Hz`, `GO_pfc = +1.302 Hz`; repeat-run `max_rel_diff = 0.000000` |
| `LR4-G6_visualizations_generated` | **`PASS`** | `4/4` relative-path `V0–V3` figures saved and visually inspected (`passed = True, mg = 0.30, e_lag=60 ms` in `V3` suptitle; zero clipping/overlap) |

*H3 count reconciliation:* Top-level gates `LR4-G1..G6` = **`6/6` PASS**. All `10` gate keys = **`10/10` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `210/210` main trials (`5` arms × `4` conds × `10` seeds + `10` `no_stim_full`) completed with `0` aborts; `8/8` `dt=0.05 ms` trials completed with `0` aborts.

## 2. 7-Area Local–Global Hierarchical Dissociation (`Full`, `n = 10`, Unshifted `ev_p4_hz`)

- **Hierarchy × Oddball interaction** `(GO_PFC − GO_V1) − (LO_PFC − LO_V1)`: **`+1.701 Hz`** (`SE = 0.587`, `CI95 = [+0.373, +3.030]`, `p_sf = 0.015625`).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| **V1** | `+1.701` (`0.355`, `10/10`, `0.00195`) | `+0.538` (`0.213`, `7/10`, `0.02734`) | `+0.365` (`0.25781`) | `+0.712` (`0.09375`) |
| **V2** | `+1.771` (`0.383`, `10/10`, `0.00195`) | `+0.295` (`0.306`, `6/10`, `0.39062`) | `+0.069` (`0.92188`) | `+0.521` (`0.40625`) |
| **V4** | `+1.953` (`0.369`, `10/10`, `0.00195`) | `+0.391` (`0.286`, `6/10`, `0.26562`) | `+0.104` (`1.00000`) | `+0.677` (`0.25000`) |
| **TEO** | `+1.953` (`0.335`, `10/10`, `0.00195`) | `+0.547` (`0.262`, `7/10`, `0.10938`) | `+0.365` (`0.45312`) | `+0.729` (`0.25000`) |
| **LIP** | `+2.014` (`0.230`, `10/10`, `0.00195`) | `+0.903` (`0.235`, `8/10`, `0.00781`) | `+1.146` (`0.05469`) | `+0.660` (`0.23438`) |
| **FEF** | `+1.858` (`0.247`, `10/10`, `0.00195`) | `+0.747` (`0.212`, `8/10`, `0.01562`) | `+1.389` (`0.01562`) | `+0.104` (`0.88281`) |
| **PFC** | `+2.161` (`0.420`, `10/10`, `0.00195`) | **`+2.700`** (`0.292`, `10/10`, `0.00195`) | **`+4.010`** (`0.00195`) | `+1.389` (`0.03125`) |

## 3. Causal Ablations, Un-Gated Findings & Robustness

- **STD necessity:** `V1 LO(Full−NoSTD) = +1.753 Hz` (`SE = 0.476`, `10/10`, `p_sf = 0.001953`).
- **Context necessity:** `PFC GO(Full−C0) = +2.031 Hz` (`SE = 0.395`, `9/10`, `p_sf = 0.003906`).
- **Top-down feedback ablation (unresolved, matches `Lite`/`Mid R4` and `Large R4 v1`):** `V4 GO(Full−NoFB) = -0.156 Hz` (`SE = 0.465`, `4/10`, `p_sf = 0.800781`); `PFC GO(Full−NoFB) = -0.443 Hz` (`SE = 0.368`, `5/10`, `p_sf = 0.263672`).
- **Ephaptic ablation (`Full − α=0.0`, un-gated):** Unlike `Large R4 v1` (`[16151..16160]`, where `LO_mean` fell across all `7` areas at uncorrected `p_sf < 0.05` and `V1`/`V2` survived Bonferroni ×7), on `[16361..16370]` **no area reached uncorrected `p_sf < 0.05`** for either `LO_mean` (`-0.373..+0.451 Hz`, min `p_sf = 0.08789` in `FEF`) or `GO_mean` (`-0.347..+0.616 Hz`, min `p_sf = 0.12305` in `LIP`). Active fixation error difference (`AAAA_dev`): `+0.0589` (`p_sf = 0.013672`).
- **Both shifted and unshifted `LR4-G4d` pass on fresh seeds:** Because `[16361..16370]` cleared `e_B > 0.15` and `e_A > 0.05` under **both** the frozen conduction-lag-aligned `[60, 220) ms` window (`e_B = +0.2060`, `e_A = +0.1194`) **and** the unshifted `[0, 160) ms` window (`e_B = +0.1607`, `e_A = +0.0755`, both `10/10`, `p_sf = 0.001953`), qualification does not depend solely on window shifting. `Large R4 v1` (`6404b4d5`, `e_B = +0.1280` unshifted) remains preserved verbatim as `PARTIAL_NEGATIVE`.
- **`Large R1` slew-tradeoff continuity note:** `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`; at `mg = 0.30`, `Large R1` completed `10/10` with `mean_active_error = 0.5151 > LR1-G3 < 0.50`.
- **Mechanistic Scope & Boundary:** Qualifies continuous `16.6 s` non-reset `GLO` dissociation on `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `mg = 0.30`, frozen `LiteR4Params` GLO/`sSTD`, `e_lag_steps = 3` readout alignment over unchanged `160 ms` width). Preserves `Large R4 v1` (`6404b4d5`) immutably. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r4_v2_v0_schematic.png`](figures/large_r4_v2_v0_schematic.png)
- `V1`: [`figures/large_r4_v2_v1_spont_raster.png`](figures/large_r4_v2_v1_spont_raster.png)
- `V2`: [`figures/large_r4_v2_v2_closed_loop.png`](figures/large_r4_v2_v2_closed_loop.png)
- `V3`: [`figures/large_r4_v2_v3_atlas.png`](figures/large_r4_v2_v3_atlas.png) *(titled `passed = True, mg = 0.30, e_lag=60 ms, seeds = 16361..16370`; all 3 panels crisp, zero clipping/overlap)*

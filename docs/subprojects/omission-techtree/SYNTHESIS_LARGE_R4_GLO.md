# Synthesis: Tier 3 `Large` — Rung 4 (`fixation glo`, `v1`, `r1.motor_gain = 0.30`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (**`5/6` top-level gates / `8/10` gate keys `PASS`; `2/10` `False`** — `LR4-G1` [`0/210` aborts, `leak = 0.0`], `LR4-G2`, `LR4-G3` [`10/10` all 4 conds + `NoStim`], **`LR4-G4a` [`yhat_A = +0.5198`, `yhat_B = +0.5118`, `10/10`]**, **`LR4-G4b` [`V1 LO = +1.233 Hz`, `Full−NoSTD = +1.667 Hz`, `10/10`]**, **`LR4-G4c` [`PFC GO = +2.804 Hz`, `GO_on_B = +4.219 Hz`, `Full−C0 = +2.214 Hz`, `10/10`]**, `LR4-G5` [`dt = 0.05 ms` OK, `repeat = 0.0`], and `LR4-G6` ALL `PASS`; sole failing sub-check: **`LR4-G4d_surprise_current_dissociation`** [`e_B = +0.1280 < 0.15`, `p_sf = 0.005859`, `9/10` pos; `e_A = +0.1020 > 0.05`], propagating to composite `LR4-G4`; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `a0a6bd0f` (`origin/dev`, critic `4d338fbc` `ACCEPT_WITH_NOTES 96/100`)  
**Parent baseline:** `Large R3 v6` `QUALIFIED` (`bcc35f93`, `6/6` / `9/9`, `0/120` aborts, critic `ACCEPT_WITH_NOTES 98/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r4_glo_v1.json`](../../../works/fixation-oglo/data/techtree_large_r4_glo_v1.json) (`elapsed_s = 828.15 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R4_DEV_SEEDS_10 = [16151..16160]` (`dt=0.05 ms` on `[16151, 16152]`; locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR4-G1..LR4-G6`, All 10 Keys, Exact Frozen `MR4` Thresholds)

| Gate Key | Result | Evidence |
|---|---|---|
| `LR4-G1_parity_psth_aborts_and_zero_leak` | **`PASS`** | `alpha=0` & `sSTD w_scale=1` parity `True`; `eph_cross_area_edges = 0`; `all_psth_complete = True`; **`total_aborts = 0`** (`per_arm_aborts`: all `6` entries `= 0`); `max_pre_p4_leak_hz = 0.0` |
| `LR4-G2_admissibility_bounds_and_stationarity` | **`PASS`** | `all_finite = True`; `E ∈ [4.36, 5.67] Hz`, `PV ∈ [7.38, 9.18] Hz`; `max_cell_rate = 12.96 Hz` (`NoStim`); `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`; `NoStim |drift_e| ∈ [0.0028, 0.0438] Hz`; `NoStim yhat_p4` `A = B = 0.0000` (full-trial `max_yhat = 0.0586`) |
| `LR4-G3_continuous_16s_fixation` | **`PASS`** | `10/10` completed in all `4` `full` conditions (`err ∈ [0.2444, 0.2640]`) and `no_stim_full` (`err = 0.1734`) |
| `LR4-G4_glo_dissociation_and_necessity` | **`FAIL`** | Composite (`G4a and G4b and G4c and G4d`); fails solely via `LR4-G4d` |
| `LR4-G4a_context_yhat_dissociation` | **`PASS`** | `yhat_A(AAAA−AAAB) = +0.5198` (`SE = 0.0429`, `10/10`, `p_sf = 0.001953`); `yhat_B(AAAB−AAAA) = +0.5118` (`SE = 0.0537`, `10/10`, `p_sf = 0.001953`) |
| `LR4-G4b_local_oddball_and_sstd` | **`PASS`** | `V1 LO_mean = +1.233 Hz` (`SE = 0.203`, `10/10`, `p_sf = 0.001953`); `V1 LO(Full−NoSTD) = +1.667 Hz` (`SE = 0.207`, `10/10`, `p_sf = 0.001953`) |
| `LR4-G4c_global_oddball_and_ctx` | **`PASS`** | `PFC GO_mean = +2.804 Hz` (`SE = 0.386`, `10/10`, `p_sf = 0.001953`); `PFC GO_on_B = +4.219 Hz` (`p_sf = 0.003906`); `PFC GO(Full−C0) = +2.214 Hz` (`SE = 0.376`, `10/10`, `p_sf = 0.001953`) |
| `LR4-G4d_surprise_current_dissociation` | **`FAIL`** | **`e_B(dev−std) = +0.1280`** (`SE = 0.0318`, `9/10`, `p_sf = 0.005859`, **below frozen `> 0.15` by `0.0220`**); `e_A(dev−std) = +0.1020` (`SE = 0.0181`, `9/10`, `p_sf = 0.003906`, passes `> 0.05`) |
| `LR4-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt=0.05 ms` (`[16151, 16152]`): `all_completed`, `0` aborts, `all_finite`, `max_rate = 12.49 Hz`, `LO_v1 = +0.911 Hz`, `GO_pfc = +3.385 Hz`; repeat-run `max_rel_diff = 0.000000` |
| `LR4-G6_visualizations_generated` | **`PASS`** | `4/4` relative-path `V0–V3` figures saved and visually inspected (`passed = False, mg = 0.30` in `V3` suptitle; zero clipping/overlap) |

*H3 count reconciliation:* Top-level gates `LR4-G1..G6` = **`5/6` PASS**, `1/6` FAIL (`LR4-G4`). All `10` gate keys = **`8/10` PASS**, `2/10` FAIL (`LR4-G4`, `LR4-G4d`). `sum(per_arm_aborts.values()) = 0 == total_aborts`. `210/210` main trials (`5` arms × `4` conds × `10` seeds + `10` `no_stim_full`) completed with `0` aborts; `8/8` `dt=0.05 ms` trials completed with `0` aborts.

## 2. 7-Area Local–Global Hierarchical Dissociation (`Full`, `n = 10`)

- **Hierarchy × Oddball interaction** `(GO_PFC − GO_V1) − (LO_PFC − LO_V1)`: **`+2.778 Hz`** (`SE = 0.689`, `CI95 = [+1.219, +4.337]`, `p_sf = 0.001953`).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| **V1** | `+1.233` (`0.203`, `10/10`, `0.00195`) | `+0.191` (`0.207`, `7/10`, `0.37891`) | `+0.451` (`0.13281`) | `-0.069` (`0.91016`) |
| **V2** | `+1.215` (`0.214`, `9/10`, `0.00391`) | `+0.087` (`0.276`, `4/10`, `0.79688`) | `+0.399` (`0.43750`) | `-0.226` (`0.75000`) |
| **V4** | `+1.372` (`0.255`, `9/10`, `0.00391`) | `+0.017` (`0.285`, `4/10`, `1.00000`) | `+0.295` (`0.48438`) | `-0.260` (`0.73047`) |
| **TEO** | `+1.484` (`0.298`, `10/10`, `0.00391`) | `+0.078` (`0.209`, `4/10`, `0.84375`) | `+0.365` (`0.45312`) | `-0.208` (`0.78125`) |
| **LIP** | `+1.484` (`0.275`, `9/10`, `0.00391`) | `+0.182` (`0.190`, `5/10`, `0.45312`) | `+0.469` (`0.53125`) | `-0.104` (`0.89062`) |
| **FEF** | `+0.877` (`0.262`, `8/10`, `0.01367`) | `+0.443` (`0.232`, `7/10`, `0.10742`) | `+1.146` (`0.03320`) | `-0.260` (`0.78125`) |
| **PFC** | `+1.068` (`0.369`, `8/10`, `0.01953`) | **`+2.804`** (`0.386`, `10/10`, `0.00195`) | **`+4.219`** (`0.00391`) | `+1.389` (`0.10938`) |

## 3. Causal Ablations, Un-Gated Findings & Diagnosis

- **STD necessity:** `V1 LO(Full−NoSTD) = +1.667 Hz` (`SE = 0.207`, `10/10`, `p_sf = 0.001953`).
- **Context necessity:** `PFC GO(Full−C0) = +2.214 Hz` (`SE = 0.376`, `10/10`, `p_sf = 0.001953`).
- **Top-down feedback ablation (unresolved, matches `Lite`/`Mid R4`):** `V4 GO(Full−NoFB) = -0.330 Hz` (`SE = 0.347`, `4/10`, `p_sf = 0.386719`); `PFC GO(Full−NoFB) = +0.208 Hz` (`SE = 0.472`, `5/10`, `p_sf = 0.667969`).
- **Ephaptic ablation (`Full − α=0.0`, un-gated):** Adding `α = 0.02` reduced `LO_mean` across all `7` areas at uncorrected `p_sf < 0.05` (`V1: -1.311, p = 0.00195`; `V2: -1.406, p = 0.00195`; `V4: -1.224, p = 0.01563`; `TEO: -1.120, p = 0.03125`; `LIP: -1.033, p = 0.02344`; `FEF: -0.990, p = 0.00781`; `PFC: -1.762, p = 0.04492 Hz`; under Bonferroni ×7 only `V1` and `V2` remain `< 0.05` [`p_bonf = 0.0137`]), while `GO_mean` differences were small and non-significant (`+0.113..+0.252 Hz`, `p ≥ 0.484`). Active fixation error difference (`AAAA_dev`): `+0.0547` (`p_sf = 0.001953`).
- **Sole failure diagnosis (`LR4-G4d`, `e_B = +0.1280 < 0.15`):** Both `e_B` (`9/10` pos, `p_sf = 0.005859`) and `e_A` (`9/10` pos, `p_sf = 0.003906`) are statistically positive, and `PFC GO_mean` (`+2.804 Hz`, `10/10`) and `PFC GO_on_B` (`+4.219 Hz`) strongly pass `LR4-G4c`. Whether `e_B` attenuation relative to `Mid R4` (`+0.2213`) reflects `Large`'s longer stimulus-onset-to-`PFC` `t20` latency (`~68 ms` vs `~50 ms`) inside the unshifted `[0, 160) ms` readout window, lower `y_tgt` peak, or higher `AAAB_std` `y_hat[B]` baseline (`INFERRED`) requires direct diagnostic inspection of `y_tgt` / `y_hat` traces before designing `Large R4 v2`.
- **`Large R1` slew-tradeoff continuity note:** `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`; at `mg = 0.30`, `Large R1` completed `10/10` with `mean_active_error = 0.5151 > LR1-G3 < 0.50`.
- **Mechanistic Scope & Boundary:** Evaluates continuous `16.6 s` non-reset `GLO` dissociation on `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `mg = 0.30`, frozen `LiteR4Params` GLO/`sSTD`). Preserves `PARTIAL_NEGATIVE` outcome verbatim without threshold relaxation. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r4_v0_schematic.png`](figures/large_r4_v0_schematic.png)
- `V1`: [`figures/large_r4_v1_spont_raster.png`](figures/large_r4_v1_spont_raster.png)
- `V2`: [`figures/large_r4_v2_closed_loop.png`](figures/large_r4_v2_closed_loop.png)
- `V3`: [`figures/large_r4_v3_atlas.png`](figures/large_r4_v3_atlas.png) *(honestly titled `passed = False, mg = 0.30, seeds = 16151..16160`; all 3 panels crisp, zero clipping/overlap)*

# Synthesis: Tier 4 `Extra` — Rung 4 `v4` (`fixation glo`, `n = 20` Power-Only Replication) — `QUALIFIED`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`QUALIFIED`** (**`6/6` top-level gates / `10/10` gate keys `PASS`**; **`420/420` main + `8/8` `dt = 0.05 ms` completed, `0/428` aborts**, `NO_NONFINITE`, `leak = 0.0`, `repeat_max = 0.0`, **`yhat_A = +0.4977` (`20/20`)**, **`yhat_B = +0.5392` (`20/20`)**, **`V1 LO = +1.719 Hz` (`20/20`, `Full − NoSTD = +1.845 Hz`, `20/20`)**, **`PFC GO = +2.856 Hz` (`18/20`, `GO_on_B = +3.681 Hz` [`20/20`], `GO_on_A = +2.031 Hz`, `Full − C0 = +2.157 Hz` [`18/20`])**, **`e_B = +0.2230` (`20/20`)**, **`e_A = +0.0991` (`18/20`, `p_sf = 1.66e-4`)**, **`H×O = +1.693 Hz` (`SE = 0.325`, `p_sf = 1.30e-4`)**)  
**Pre-exec freeze SHA:** `5baa0dee924a357679ee98d86ab56cbaeebbdb20`  
**Parent seals:** `Extra R4 v1` (`aee68dc0`, `PARTIAL_NEGATIVE`, `9/10`) · `Extra R4 v2` (`bc3f54ed`, `PARTIAL_NEGATIVE`, `8/10`) · `Extra R4 v3` (`aff7d475`, `PARTIAL_NEGATIVE`, `8/10`) · `Extra R2 v1` (`3950cd95`) · `Extra R3 v3` (`90ff87f9`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r4_glo_v4.json`](../../../works/fixation-oglo/data/techtree_extra_r4_glo_v4.json) (`elapsed_s = 2040.1 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R4_V4_DEV_SEEDS_20 = [17371..17390]` (`dt = 0.05 ms` on `[17371, 17372]`; locked confirmatory `[17127..17134]` untouched)  
**Single principal delta vs `v3` (`aff7d475`):** Fresh-cohort sample size **`n = 10 -> 20`** (`420` main + `8` `dt = 0.05 ms` trials; zero model, parameter, timeout, lag, or numeric gate-threshold changes; proportional count gates `18/20` & `16/20`).  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` kernel pairs).

---

## 1. Gate Summary (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

| Gate Key | Result | Evidence |
|---|---|---|
| `ER4-G1_parity_psth_aborts_and_zero_leak` | **`PASS`** | **`420/420` main completed, `all_psth_complete = True`, `total_aborts = 0`**, `alpha=0` & `w_scale=1` parity `True`, `eph_cross_area_edges = 0`, `max_pre_p4_leak_hz = 0.0` |
| `ER4-G2_admissibility_bounds_and_stationarity` | **`PASS`** | `all_finite = True`, global `max_cell_rate = 13.37 Hz` (`no_stim_full`), `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `E ∈ [4.49, 5.69] Hz`, `PV ∈ [7.34, 9.36] Hz`, `NoStim |drift_e| ∈ [0.005, 0.037] Hz`, `NoStim yhat_p4 = 0.0000 / 0.0000` (full-trial `max_yhat = 0.0919`) |
| `ER4-G3_continuous_16s_fixation` | **`PASS`** | `full` all `4` conds & `no_stim_full` `n_completed = 20/20` (`>= 18/20`), `active_err = 0.1697–0.1726` (`full`) / `0.1400` (`NoStim`) `< 0.50` |
| `ER4-G4_glo_dissociation_and_necessity` | **`PASS`** | Composite (`ER4-G4a and ER4-G4b and ER4-G4c and ER4-G4d`): `True` |
| `ER4-G4a_context_yhat_dissociation` | **`PASS`** | `yhat_A = +0.4977` (`SE = 0.0349`, `20/20`, `p_sf = 1.91e-6`); `yhat_B = +0.5392` (`SE = 0.0285`, `20/20`, `p_sf = 1.91e-6`) |
| `ER4-G4b_local_oddball_and_sstd` | **`PASS`** | `V1 LO_mean = +1.719 Hz` (`SE = 0.167`, `20/20`, `p_sf = 1.91e-6`); `V1 LO(Full − NoSTD) = +1.845 Hz` (`SE = 0.210`, `20/20`, `p_sf = 1.91e-6`) |
| `ER4-G4c_global_oddball_and_ctx` | **`PASS`** | **Lag-aligned `[80, 240) ms`:** `PFC GO_mean = +2.856 Hz` (`18/20`, `p_sf = 1.72e-5`); `GO_on_B = +3.681 Hz` (`20/20`, `p_sf = 1.91e-6`); `Full − C0 = +2.157 Hz` (`18/20`, `p_sf = 2.17e-4`). **Unshifted `[0, 160) ms`:** `GO_mean = +1.658 Hz` (`18/20`, `p_sf = 7.25e-5`), `GO_on_B = +3.064 Hz`, `C0 = +0.673 Hz`, `Full − C0 = +0.985 Hz` (`17/20`, `p_sf = 4.39e-4`) |
| `ER4-G4d_surprise_current_dissociation` | **`PASS`** | **Gated `[80, 240) ms` (`lag=4`):** `e_B = +0.2230` (`SE = 0.0253`, `20/20`, `p_sf = 1.91e-6`); `e_A = +0.0991` (`SE = 0.0197`, `18/20`, `p_sf = 1.66e-4`). **Unshifted `[0, 160) ms`:** `e_B = +0.1173` (`20/20`, `p_sf = 1.91e-6`), `e_A = +0.0155` (`12/20`, `p_sf = 4.88e-4`) |
| `ER4-G5_ephaptic_dt_and_determinism` | **`PASS`** | `dt = 0.05 ms` (`[17371, 17372]`): `8/8` completed, `0` aborts, finite, `max_rate = 12.61 Hz`, `LO_v1 = +1.953 Hz`, `GO_pfc = +2.170 Hz`; repeat `max_rel_diff = 0.0` |
| `ER4-G6_visualizations_generated` | **`PASS`** | `4/4` relative-path `V0–V3` PNGs saved and visually inspected (`passed = True, kp = 320, mg = 0.20, e_lag=80 ms, ev_lag=R2, n = 20` in `V3` suptitle; zero clipping/overlap) |

*H3 arithmetic reconciliation:* Top-level gates `ER4-G1..G6` = **`6/6` PASS**. All `10` gate keys = **`10/10` PASS**. `sum(per_arm_aborts.values()) = 0 == total_aborts`. `420/420` main trials (`5` arms × `4` conds × `20` + `20` `no_stim_full`) + `8/8` `dt = 0.05 ms` trials completed (`0` aborts). `0` `NaN`/`Infinity` entries (`NO_NONFINITE`). Note: shared `_summary_stats` uses `z = 1.96` for `df = 19` rather than `t_{0.975,19} = 2.093`; no gate reads `ci95`.

---

## 2. 10-Area Local–Global Dissociation (`Full`, `n = 20`, `ev_area_lag_steps = R2`)

- **`Hierarchy × Oddball` interaction** (`.arms.full.hierarchy_x_oddball`): **`+1.693 Hz`** (`SE = 0.325`, `p_sf = 1.30e-4`).

| Area | `LO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_mean` (Hz, SE, `n_pos`, `p_sf`) | `GO_on_B` (Hz, `p_sf`) | `GO_on_A` (Hz, `p_sf`) |
|---|---|---|---|---|
| `V1` | `+1.719` (`0.167`, `20/20`, `1.91e-6`) | `+0.599` (`0.167`, `17/20`, `0.00267`) | `+0.816` (`0.00328`) | `+0.382` (`0.13225`) |
| `V2` | `+1.801` (`0.231`, `18/20`, `7.63e-6`) | `+0.612` (`0.195`, `15/20`, `0.00766`) | `+0.877` (`0.00659`) | `+0.347` (`0.28564`) |
| `V4` | `+1.645` (`0.184`, `19/20`, `3.81e-6`) | `+0.655` (`0.234`, `14/20`, `0.01349`) | `+0.894` (`0.01465`) | `+0.417` (`0.23083`) |
| `MT` | `+1.793` (`0.226`, `19/20`, `7.63e-6`) | `+0.586` (`0.209`, `14/20`, `0.01489`) | `+0.825` (`0.00977`) | `+0.347` (`0.35571`) |
| `TEO` | `+1.589` (`0.210`, `19/20`, `1.34e-5`) | `+0.599` (`0.243`, `14/20`, `0.02736`) | `+0.773` (`0.02441`) | `+0.425` (`0.24109`) |
| `TE` | `+1.753` (`0.225`, `19/20`, `7.63e-6`) | `+0.590` (`0.218`, `13/20`, `0.02020`) | `+0.851` (`0.00977`) | `+0.330` (`0.40576`) |
| `LIP` | `+1.510` (`0.244`, `18/20`, `5.53e-5`) | `+0.608` (`0.263`, `14/20`, `0.03412`) | `+0.755` (`0.04443`) | `+0.460` (`0.18463`) |
| `7A` | `+1.727` (`0.223`, `18/20`, `7.63e-6`) | `+0.521` (`0.220`, `14/20`, `0.03263`) | `+0.747` (`0.00879`) | `+0.295` (`0.46436`) |
| `FEF` | `+1.632` (`0.224`, `19/20`, `7.63e-6`) | `+0.582` (`0.273`, `13/20`, `0.04968`) | `+0.694` (`0.06653`) | `+0.469` (`0.19507`) |
| `PFC` | **`+2.283`** (`0.277`, `19/20`, `7.63e-6`) | **`+2.856`** (`0.367`, `18/20`, `1.72e-5`) | **`+3.681`** (`1.91e-6`) | **`+2.031`** (`0.00287`) |

---

## 3. Causal Ablations & Key Scientific Findings

- **STD necessity:** `V1 LO(Full − NoSTD) = +1.845 Hz` (`SE = 0.210`, `20/20`, `p_sf = 1.91e-6`; `NoSTD V1 LO = -0.126 Hz`).
- **Context necessity:** `PFC GO(Full − C0) = +2.157 Hz` (`SE = 0.437`, `18/20`, `p_sf = 2.17e-4`; `C0 PFC GO = +0.699 Hz`).
- **Top-down feedback ablation (exploratory, un-gated):** With `n = 20` and R2 lag alignment, `V4 GO(Full − NoFB) = +0.595 Hz` (`SE = 0.277`, `15/20`, `p_sf = 0.046387`, marginally clearing nominal `0.05`; note `z = 1.96` vs `t_{19} = 2.093` CI note above, and unadjusted across areas). `PFC GO(Full − NoFB) = +0.608 Hz` (`SE = 0.414`, `15/20`, `p_sf = 0.161690`, NS).
- **Ephaptic active-error ablation (non-gating):** `active_err(Full − α=0)` on `AAAA_dev` = `+0.0158` (`SE = 0.0109`, `12/20`, `p_sf = 0.160069`).
- **Unshifted `[0, 160) ms` transparency:** On this fresh `n = 20` cohort, even unshifted `PFC Full − C0` cleared `> 0.8 Hz` (`+0.985 Hz, 17/20, p_sf = 4.39e-4`) and `e_A` stayed below `0.05` (`+0.0155, p_sf = 4.88e-4`), confirming again that `e_lag_steps = 4` (`80 ms`) aligns `e_p4` to `PFC`'s `89.1 ms` arrival latency while `ev_area_lag_steps = R2` cleanly isolates the hierarchical `GO` jump.
- **Preserved lineage & boundary:** `Extra R4 v1` (`aee68dc0`), `v2` (`bc3f54ed`), and `v3` (`aff7d475`) remain preserved immutably as `PARTIAL_NEGATIVE`. `Extra R1 v2` (`7f4cb6d5`) and `Extra R2 v1` (`3950cd95`) remain sealed at `mg = 0.45`; `R3 v3` (`90ff87f9`) and `R4 v4` use `mg = 0.20`. Joint single-parameter consolidation across `R1–R8` follows `32/32`.

---

## 4. Visualizations

- `V0`: [`figures/extra_r4_v4_v0_schematic.png`](figures/extra_r4_v4_v0_schematic.png) *(crisp, zero overlap, Tol wine `#882255` for `TE`)*
- `V1`: [`figures/extra_r4_v4_v1_spont_raster.png`](figures/extra_r4_v4_v1_spont_raster.png) *(`seed=17371`, `max = 14.0 Hz`, `v_corr = 0.3612`)*
- `V2`: [`figures/extra_r4_v4_v2_closed_loop.png`](figures/extra_r4_v4_v2_closed_loop.png) *(clean `pad=28` title/legend spacing, `aborts = 0`, `~5.3 s` acquisition)*
- `V3`: [`figures/extra_r4_v4_v3_atlas.png`](figures/extra_r4_v4_v3_atlas.png) *(titled `passed = True, kp = 320, mg = 0.20, e_lag=80 ms, ev_lag=R2, seeds = 17371..17390, n = 20`; textbook 10-area hierarchy in Panel B)*

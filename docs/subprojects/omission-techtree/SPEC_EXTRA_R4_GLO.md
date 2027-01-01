# Pre-Execution Specification: Tier 4 `Extra` — Rung 4 (`fixation glo`, 10 Areas, `N = 450`, `n = 10`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Extra R1 v2` (`7f4cb6d5`, `QUALIFIED`, `kp = 320.0`, `mg = 0.45`) · `Extra R2 v1` (`3950cd95`, `QUALIFIED`, `t20 = [10.2..89.1] ms`) · `Extra R3 v3` (`90ff87f9`, `QUALIFIED`, `kp = 320.0`, `mg = 0.20`, `9/9` gate keys, `0/126` aborts) · `Large R4 v2` (`QUALIFIED`, `e_lag_steps = 3 == LARGE_R3_AREA_LAG_STEPS["PFC"]`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in both main runner and spawn workers; `build_adexeph_network("extra")`, `N = 450` = `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R4_DEV_SEEDS_10 = [17161..17170]`** (`dt = 0.05 ms` on `[17161, 17162]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, `R3 v1` `[17141..17160]`, and overflow `R1 v2`/`R3 v2`/`R3 v3` `[17301..17350]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r4_glo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen Configuration & Diagnostic Pilot Basis

**Configuration (`EXTRA_R4_PARAMS` & `EXTRA_R4_E_LAG_STEPS`):**
```python
EXTRA_R4_PARAMS = LiteR4Params(
    r3=LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20))
)
EXTRA_R4_E_LAG_STEPS = EXTRA_R3_AREA_LAG_STEPS["PFC"]  # 4 steps = 80 ms
```
- Carries forward `Extra R3 v3`'s qualified `r1` controller parameters (`kp_sens_pA = 320.0`, `motor_gain = 0.20`) with strictly unchanged frozen `LiteR4Params` GLO/sSTD parameters (`stim_pA = 220.0`, `u_dep = 1.20`, `x_min = 0.45`, `tau_r_ctx_s = 0.08`, `r_ctx_base_hz = 10.0`, `y_norm_hz = 8.0`, `env_decay = 0.85`, `onset_gain = 1.4`, `onset_lag_steps = 8`, `tau_rep_s = 0.85`, `th_rep = 1.15`, `th_width = 0.25`, `eta_T = 6.0`, `tau_T_s = 8.0`, `g_ctx_pA = 640.0`, `g_fb = 0.25`, `evoked_window_steps = 8` = `160 ms`).
- **Readout conduction-lag alignment (`e_lag_steps = 4` = `80 ms`):** Mirrors `Large R4 v2` (`e_lag_steps = LARGE_R3_AREA_LAG_STEPS["PFC"] = 3`), aligning the unchanged 8-step (`160 ms`) `e_p4_mean` readout window to `[80, 240) ms` from `Extra R2 v1`'s sealed `t20_PFC = 89.1 ms` (`floor(89.1 / 20) = 4`). `ev_p4_hz` remains conservative and unshifted at `[0, 160) ms`, and `unshifted_e_p4_full` (`[0, 160) ms`) is recorded alongside the gated contrast for full transparency.
- **Reused verified trial engine:** Reuses tier-generic `run_large_glo_trial` (verified bitwise identical to `run_adexeph_glo_trial` at `e_lag_steps = 0`).
- **Continuity / trade-off note:** `Extra R1 v2` (`7f4cb6d5`) and `Extra R2 v1` (`3950cd95`) remain sealed verbatim at `motor_gain = 0.45`; `Extra R3 v3` (`90ff87f9`) and `Extra R4` use `motor_gain = 0.20` for continuous `16 s` closed-loop stability across `10` areas. Joint single-configuration qualification across `R1–R8` belongs to post-`32/32` unified consolidation.

**Phase 0 diagnostic pilot (`diag_seeds = [17135, 17136]`, `full` arm × `4` conditions = `8` trials, `elapsed = 106.2 s`):**
*Statistical scope:* `n = 2` is a diagnostic safety/alignment check only (smallest exact two-sided sign-flip `p = 0.5`); no parameters were tuned on these seeds. Formal qualification runs strictly on fresh unseen `EXTRA_R4_DEV_SEEDS_10 = [17161..17170]`.

| Metric (`n = 2` diag) | Value | Notes |
|---|---:|---|
| Completed / Aborts | `8/8` / `0` | `mean_active_error = 0.1496`, `max_cell_rate_hz = 12.51 Hz` |
| `yhat_sep_A` (`AAAA−AAAB`) | `+0.4840` | `AAAA_std = 0.6769`, `AAAB_std = 0.1928` |
| `yhat_sep_B` (`AAAB−AAAA`) | `+0.3992` | `AAAB_std = 0.6892`, `AAAA_std = 0.2899` |
| `e_B` (`[80, 240) ms`, `lag=4`) | `+0.1620` | `AAAA_dev[1] = 0.3035`, `AAAB_std[1] = 0.1415` (unshifted `[0, 160) ms`: `+0.0859`) |
| `e_A` (`[80, 240) ms`, `lag=4`) | `+0.0629` | `AAAB_dev[0] = 0.0945`, `AAAA_std[0] = 0.0316` (unshifted `[0, 160) ms`: `+0.0000`) |
| `V1 LO_mean` / `PFC LO_mean` | `+0.738` / `+1.953 Hz` | `V1`–`PFC` `LO_mean`: `+0.130..+1.953 Hz` across all `10` areas (`n = 2`) |
| `PFC GO_mean` / `GO_on_B` | `+0.911` / `+1.823 Hz` | `GO_on_A = +0.000 Hz` (`n = 2` diagnostic; no tuning performed) |

## 2. Qualification Gates (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

Identical thresholds to `LR4-G1..LR4-G6` (`large_r4_glo.py`) and `MR4-G1..MR4-G6`:
- `ER4-G1_parity_psth_aborts_and_zero_leak`: `alpha = 0` & `w_scale = 1` parity, `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `max_pre_p4_leak_hz == 0.0`.
- `ER4-G2_admissibility_bounds_and_stationarity`: `all_finite`, `max_cell_rate < 80 Hz`, `x_syn in [0.45, 1.0]`, `y_hat in [0.0, 1.0]`, all `10` areas mean `E in [1, 25] Hz` & `PV in [2, 50] Hz`, `NoStim |drift_e| < 1.5 Hz`, `NoStim max(yhat_p4) < 0.05`.
- `ER4-G3_continuous_16s_fixation`: all `4` `full` conditions and `no_stim_full` `n_completed >= 9/10`, `mean_active_error < 0.50`.
- `ER4-G4_glo_dissociation_and_necessity`: composite (`ER4-G4a and ER4-G4b and ER4-G4c and ER4-G4d`).
- `ER4-G4a_context_yhat_dissociation`: `yhat_A > 0.30`, `yhat_B > 0.30`, both `>= 8/10` pos, `p_sf < 0.05`.
- `ER4-G4b_local_oddball_and_sstd`: `V1 LO_mean > 1.0 Hz`, `Full − NoSTD > 0.5 Hz`, both `p_sf < 0.05`.
- `ER4-G4c_global_oddball_and_ctx`: `PFC GO_mean > 1.0 Hz`, `GO_on_B > 1.0 Hz`, `Full − C0 > 0.8 Hz`, all `p_sf < 0.05`.
- `ER4-G4d_surprise_current_dissociation`: `e_B > 0.15`, `e_A > 0.05`, both `p_sf < 0.05`, evaluated over `[80, 240) ms` (`e_lag_steps = 4`, exact `8`-step = `160 ms` width; unshifted `[0, 160) ms` recorded alongside).
- `ER4-G5_ephaptic_dt_and_determinism`: `dt = 0.05 ms` (`[17161, 17162]`) `8/8` completed, `0` aborts, finite, `max_cell_rate < 80 Hz`, `V1 LO_mean > 0`, `PFC GO_mean > 0`; repeat-run (`seed = 17161`) `max_rel_diff <= 0.01`.
- `ER4-G6_visualizations_generated`: exact `{"V0","V1","V2","V3"}` PNG files `> 1000 B`, relative paths, 10-area Okabe-Ito/Tol palette with distinct Tol wine `#882255` for `TE`, dynamic `V4`/`PFC` arrow lookup, `V3` suptitle matching final `passed`.

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16.6 s` non-reset `GLO` dissociation on `10` laminar `AdexEph TFNE` areas (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `kp = 320.0`, `mg = 0.20`, frozen `LiteR4Params` GLO/`sSTD`, `e_lag_steps = 4` readout alignment over unchanged `160 ms` width). Preserves `Extra R1–R3` receipts immutably. Zero threshold relaxation; unshifted `[0, 160) ms` `e_p4` is reported alongside. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

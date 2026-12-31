# Pre-Execution Specification: Tier 3 `Large` — Rung 4 `v2` (`fixation glo`, `e_lag_steps = 3`, `n = 10`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R4 v1` `PARTIAL_NEGATIVE` (`origin/dev@6404b4d5`, `5/6` top-level / `8/10` gate keys PASS, `0/210` main + `0/8` `dt=0.05` aborts, `H×O = +2.778 Hz`, `PFC GO = +2.804 Hz`, `V1 LO = +1.233 Hz`, sole miss `LR4-G4d` `e_B = +0.1280 < 0.15`, critic `ACCEPT_WITH_NOTES 97/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `252 E + 63 PV`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`, `eph_cross_area_edges = 0`, `5474` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R4_V2_DEV_SEEDS_10 = [16361..16370]`** (`dt=0.05 ms` on `[16361, 16362]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `R3 v1` `[16141..16150]`, `R4 v1` `[16151..16160]`, `R3 v2` `[16161..16180]`, `R3 v3` `[16181..16200]`, reserved `R5–R8` `[16201..16300]`, `R3 v4` `[16301..16320]`, `R3 v5` `[16321..16340]`, and `R3 v6` `[16341..16360]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r4_glo_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r4_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed Diagnostic Basis

**Single principal delta relative to `Large R4 v1` (`6404b4d5`):**
- **Readout conduction-lag alignment only:** **`e_lag_steps: 0 -> 3`** (`LARGE_R4_V2_E_LAG_STEPS = 3 == LARGE_R3_AREA_LAG_STEPS["PFC"]`, shifting the `e_p4_mean` window from `[0, 160) ms` to **`[60, 220) ms`** while keeping the exact **`8`-step (`160 ms`) window width** unchanged).
- **Zero model or circuit parameter changes:** `LARGE_R4_PARAMS` is 100% identical to `Large R4 v1` (`r1.motor_gain = 0.30`, `stim_pA = 220.0`, `tau_r_ctx_s = 0.08`, `y_norm_hz = 8.0`, `g_ctx_pA = 640.0`, `g_fb = 0.25`, `u_dep = 1.20`, `x_min = 0.45`, and all other `LiteR4Params` fields). `run_large_glo_trial(..., e_lag_steps=0)` is verified bitwise identical to `run_adexeph_glo_trial`.
- **Transparency:** Every trial also records `e_p4_mean_unshifted` (`[0, 160) ms`), and the receipt serializes `"unshifted_e_p4_full"` alongside the gated `[60, 220) ms` contrast.

**Completed spent-seed diagnostic evidence on `v1` cohort `[16151..16160]` (zero fresh/reserved/confirmatory seeds touched):**
1. **`PFC` PSTH dead-time & parameter screens (`diag_large_r4_v1_summary.json`, `957.90 s`):**
   - `V1` fires at `+0 ms` (`25.69 Hz`), while `PFC` sits in transmission dead-time across `+0, +20, +40 ms` (`0.42, 2.50, 5.00 Hz`) before bursting at `+60..+140 ms` (`21.81..14.03 Hz`, `PFC(dev−std) = +1.11..+10.70 Hz`, dipping at `+120 ms`), matching `Large R2` `t20_PFC = 67.9 ms`.
   - `stim_250` (`stim_pA: 220.0 -> 250.0 pA`, `0` aborts): **rejected** — collapsed `V1 LO(Full−NoSTD)` to `+0.043 Hz` (`p_sf = 0.93359`), while `e_B = +0.1762` (`10/10`, `p_sf = 0.00195`), `e_A = +0.0700` (`10/10`, `p_sf = 0.00195`), `PFC GO = +3.325 Hz`.
   - `ynorm_60` (`y_norm_hz: 8.0 -> 6.0 Hz`, `0` aborts): cleared all `10` frozen point/p-value thresholds (`e_B = +0.1619` `10/10` `p_sf = 0.00195`, `e_A = +0.0921` `10/10` `p_sf = 0.00195`, `PFC GO = +2.865 Hz`, `HxO = +2.569 Hz`), but weakened `V1 LO_diff` (`+1.667 -> +1.016 Hz`, `p_sf = 0.03711`) and `yhat_A` (`+0.520 -> +0.405`).
2. **`tau_r_ctx_s` filter-shortening screen (`diag_large_r4_tau_summary.json`, `890.39 s`):**
   - `tau_r_ctx_s = 0.04 s` (`0` aborts): **falsified** — spontaneous `PFC(M)` burst noise leaked during `NoStim` (`ns_yh = 0.8146`), collapsing `yhat_A = -0.1228`, `yhat_B = +0.0051`, `e_B = +0.0006`, `e_A = -0.0133`, `PFC GO = +0.755 Hz` (`diff = +0.165`, `p = 0.83008`).
   - `tau_r_ctx_s = 0.05 s` (`0` aborts): **falsified** — `ns_yh = 0.3597`, `yhat_A = +0.1776`, `yhat_B = -0.0222`, `e_B = -0.0002`, `e_A = +0.0223`, `PFC GO = +1.094 Hz` (`diff = +0.503`, `p = 0.34766`). Thus `tau_r_ctx_s = 0.08 s` is strongly pinned.
3. **`e_trace` conduction-lag verification (`diag_large_r4_elag_summary.json`, `139.76 s`):**
   - Exact `e_lag = 0` parity with `techtree_large_r4_glo_v1.json`: `err_B = 0.0`, `err_A = 0.0` (`"parity": {"passed": true}`).
   - `e_trace[p4 + k]` is identically `0.0000` across all `40` trials at `k = 0..3` (`0..60 ms`: `3` conduction bins + `1` causal update step) and `k = 11..13` (`220..260 ms`), peaking at `k = 4..8` (`+80..+160 ms`: `diff_B = +0.2047, +0.4773, +0.2442, +0.0975, +0.3069`; `k = 9, 10`: `-0.0063, -0.0454`).
   - At `e_lag_steps = 3` (`[60, 220) ms`, exact `8`-step = `160 ms` width): **`e_B = +0.1599`** (`SE = 0.0402`, `9/10` pos, `p_sf = 0.005859`, `dev = 0.2355`, `std = 0.0756`) and **`e_A = +0.1311`** (`SE = 0.0260`, `9/10` pos, `p_sf = 0.003906`, `dev = 0.1419`, `std = 0.0108`).
   - *Honest note:* Narrow-margin expectation on fresh `10` seeds (`+0.0099` above frozen `0.15` gate on spent `[16151..16160]`, which includes negative outlier seed `16152`), selected because it preserves all `v1` circuit strengths (`V1 LO_diff = +1.667 Hz`, `yhat_A/B = +0.520/+0.512`, `PFC GO = +2.804 Hz`, `H×O = +2.778 Hz`, `0/218` aborts) with zero model-parameter changes and aligns the derived `e_p4_mean` window to `[60, 220) ms` (whereas `Mid R3 v3` / `Large R3` shifted per-area spike-rate windows; here `ev_p4_hz` stays conservative at `[0, 160) ms`).
- **`Large R1` slew-tradeoff continuity note:** `Large R1` (`949842db`) and `Large R2` (`e88f2424`) remain sealed verbatim at `motor_gain = 0.45`; at `mg = 0.30`, `Large R1` completed `10/10` with `mean_active_error = 0.5151 > LR1-G3 < 0.50`.

## 2. Qualification Gates (`LR4-G1..LR4-G6`, All 10 Keys, Strictly Unchanged Thresholds)

Identical to `Large R4 v1` (`SPEC_LARGE_R4_GLO.md`) and `Mid R4` (`MR4-G1..MR4-G6`):
- `LR4-G1_parity_psth_aborts_and_zero_leak`
- `LR4-G2_admissibility_bounds_and_stationarity`
- `LR4-G3_continuous_16s_fixation`
- `LR4-G4_glo_dissociation_and_necessity` (`G4a and G4b and G4c and G4d`)
- `LR4-G4a_context_yhat_dissociation` (`yhat_A > 0.30`, `yhat_B > 0.30`, `>=8/10`, `p_sf < 0.05`)
- `LR4-G4b_local_oddball_and_sstd` (`V1 LO > 1.0`, `Full−NoSTD > 0.5`, `p_sf < 0.05`)
- `LR4-G4c_global_oddball_and_ctx` (`PFC GO > 1.0`, `GO_on_B > 1.0`, `Full−C0 > 0.8`, `p_sf < 0.05`)
- `LR4-G4d_surprise_current_dissociation` (`e_B > 0.15`, `e_A > 0.05`, `p_sf < 0.05`, evaluated over `[60, 220) ms` = `8` steps)
- `LR4-G5_ephaptic_dt_and_determinism`
- `LR4-G6_visualizations_generated`

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16.6 s` non-reset `GLO` dissociation on `7` laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `mg = 0.30`, frozen `LiteR4Params` GLO/`sSTD`, `e_lag_steps = 3` readout alignment over unchanged `160 ms` width). Preserves `Large R4 v1` (`6404b4d5`, `PARTIAL_NEGATIVE`, `8/10`), `Large R3 v1–v6` (`v6`: `bcc35f93`), `Large R2` (`e88f2424`), and `Large R1` (`949842db`) immutably. Zero threshold relaxation; unshifted `[0, 160) ms` `e_p4` is reported alongside. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

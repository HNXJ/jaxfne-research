# Pre-Execution Specification: Tier 4 `Extra` — Rung 4 `v2` (`fixation glo`, `max_total_s = 30.6 s`, `n = 10`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Extra R4 v1` `PARTIAL_NEGATIVE` (`origin/dev@aee68dc0`, `5/6` top-level / `9/10` gate keys `PASS`, `ER4-G2..G6` ALL `PASS`, `0/218` aborts, `H×O = +1.684 Hz, SE = 0.600, p_sf = 0.013672`, sole miss `ER4-G1` `all_psth_complete = False` with `205/210` completed)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in both main runner and spawn workers, `build_adexeph_network("extra")`, `N = 450` = `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint overflow dev seeds **`EXTRA_R4_V2_DEV_SEEDS_10 = [17351..17360]`** (`dt = 0.05 ms` on `[17351, 17352]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, `R3 v1` `[17141..17160]`, `R4 v1` `[17161..17170]`, and `R1 v2`/`R3 v2`/`R3 v3` `[17301..17350]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r4_glo_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r4_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed Diagnostic Basis

**Single principal delta vs `Extra R4 v1` (`aee68dc0`):**
- **Pure operational acquisition-timeout budget delta only:** `ExtraR4Params(LiteR4Params)` sets **`acq_margin_s: 7.0 -> 14.0 s`**, raising **`max_total_s: 23.6 -> 30.6 s`** (`active_duration_s = 16.6 s` unchanged).
- **Zero neural, circuit, synaptic, controller, readout, or gate changes:** Every single `LiteR4Params`, `LiteR3Params`, and `LiteR1Params` field (`kp_sens_pA = 320.0`, `motor_gain = 0.20`, `e_lag_steps = 4` = `80 ms`, `stim_pA = 220.0`, `g_ctx_pA = 640.0`, `g_fb = 0.25`, `u_dep = 1.20`, `x_min = 0.45`) is 100% identical to `Extra R4 v1`. Minor cosmetic `V0` label fix raises `e_prev (g_fb=0.25)` above the orange `PFC` label and appends `v2` to `V0–V3` titles.

**Spent-seed duration diagnostic (`diag-extra-r4-dur`, `NoStim`, `[17161..17170]`, `elapsed = 76.7 s`, zero fresh/reserved/locked seeds touched):**
- `9/10` seeds completed cleanly inside `23.60 s`: `20.64–22.24 s` (`0` aborts).
- **`seed 17167`** timed out at `23.60 s` with `0` aborts; under extended `max_total_s`, it completed cleanly at **`23.74 s`** (`0.14 s` past the `23.60 s` cap, `ext_completed = True`, `ext_psth_complete = True`, `ext_aborted = 0`).
- `max_total_s = 30.6 s` provides `> 6.8 s` headroom above `23.74 s` without altering any dynamics.

## 2. Qualification Gates (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

Identical thresholds to `Extra R4 v1` (`SPEC_EXTRA_R4_GLO.md`), `LR4-G1..LR4-G6`, and `MR4-G1..MR4-G6`:
- `ER4-G1_parity_psth_aborts_and_zero_leak`
- `ER4-G2_admissibility_bounds_and_stationarity`
- `ER4-G3_continuous_16s_fixation`
- `ER4-G4_glo_dissociation_and_necessity` (`G4a and G4b and G4c and G4d`)
- `ER4-G4a_context_yhat_dissociation` (`yhat_A > 0.30`, `yhat_B > 0.30`, `>= 8/10`, `p_sf < 0.05`)
- `ER4-G4b_local_oddball_and_sstd` (`V1 LO_mean > 1.0`, `Full − NoSTD > 0.5`, `p_sf < 0.05`)
- `ER4-G4c_global_oddball_and_ctx` (`PFC GO_mean > 1.0`, `GO_on_B > 1.0`, `Full − C0 > 0.8`, `p_sf < 0.05`)
- `ER4-G4d_surprise_current_dissociation` (`e_B > 0.15`, `e_A > 0.05`, `p_sf < 0.05`, `[80, 240) ms`, `e_lag_steps = 4`)
- `ER4-G5_ephaptic_dt_and_determinism` (`dt = 0.05 ms` on `[17351, 17352]`; repeat `seed = 17351` `max_rel_diff <= 0.01`)
- `ER4-G6_visualizations_generated` (exact `{"V0","V1","V2","V3"}` PNGs `> 1000 B`, relative paths, Tol wine `#882255` for `TE`, `V3` suptitle matching final `passed`)

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16.6 s` non-reset `GLO` dissociation on `10` laminar `AdexEph TFNE` areas (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `kp = 320.0`, `mg = 0.20`, `e_lag_steps = 4`, `max_total_s = 30.6 s`). Preserves `Extra R4 v1` (`aee68dc0`, `PARTIAL_NEGATIVE`, `9/10` gate keys) and `Extra R1–R3` immutably. Zero threshold relaxation; unshifted `[0, 160) ms` `e_p4` is reported alongside. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

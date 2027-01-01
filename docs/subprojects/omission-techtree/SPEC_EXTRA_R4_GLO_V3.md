# Pre-Execution Specification: Tier 4 `Extra` — Rung 4 `v3` (`fixation glo`, `ev_area_lag_steps = R2`, `n = 10`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Extra R4 v2` (`bc3f54ed`, `PARTIAL_NEGATIVE`, `8/10` gate keys, `210/210` main + `8/8` `dt = 0.05` completed, `0/218` aborts, sole miss `ER4-G4c` `Full − C0 = +0.686 Hz, p_sf = 0.125`) · `Extra R4 v1` (`aee68dc0`, `PARTIAL_NEGATIVE`, `9/10` gate keys, `0/218` aborts) · `Extra R2 v1` (`3950cd95`, `QUALIFIED`, `t20 = [10.2..89.1] ms`) · `Extra R3 v3` (`90ff87f9`, `QUALIFIED`, `9/9` gate keys)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in both main runner and spawn workers, `build_adexeph_network("extra")`, `N = 450` = `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint overflow dev seeds **`EXTRA_R4_V3_DEV_SEEDS_10 = [17361..17370]`** (`dt = 0.05 ms` on `[17361, 17362]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, `R3 v1` `[17141..17160]`, `R4 v1` `[17161..17170]`, and `R1 v2`/`R3 v2`/`R3 v3`/`R4 v2` `[17301..17360]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r4_glo_v3.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r4_v3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed PSTH Evidence

**Single principal delta vs `Extra R4 v2` (`bc3f54ed`):**
- **A-priori per-area conduction-lag alignment of the `ev_p4_hz` readout window only:**
  `ev_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS = {"V1": 0, "V2": 0, "V4": 1, "MT": 1, "TEO": 2, "TE": 2, "LIP": 3, "7A": 3, "FEF": 4, "PFC": 4}` (derived from sealed `Extra R2 v1` `t20` latencies `floor(t20 / 20 ms)`).
- Preserves the exact **`8`-step (`160 ms`) readout window width** (`V1`/`V2` stay `[0, 160) ms`; `PFC` shifts to `[80, 240) ms`, matching `e_lag_steps = 4`).
- **Zero neural, circuit, synaptic, controller, timeout, or gate changes:** `EXTRA_R4_V3_PARAMS == EXTRA_R4_V2_PARAMS` verbatim (`kp_sens_pA = 320.0`, `motor_gain = 0.20`, `acq_margin_s = 14.0`, `max_total_s = 30.6 s`, `e_lag_steps = 4`, all `LiteR4Params` GLO/sSTD defaults unchanged). Minor cosmetic `V0` adjustment shifts far-left `A:(0,1)/B:(2,3) / +220 pA` label left (`xlim = -0.90`, `x = -0.84`) to clear `V1` `S` box cleanly.
- **Transparency:** Every `arm` and `dt = 0.05` trial records `ev_p4_hz_unshifted` in-memory (persisted per-trial inside `dt_005_check.per_seed`), and the receipt serializes `"unshifted_pfc_go_full_and_c0"` alongside `"unshifted_e_p4_full"`.

**Spent-seed PSTH lag diagnostic (`diag-extra-r4-pfclag`, `n = 20` spent seeds `[17161..17170] + [17351..17360]`, `elapsed = 802.1 s`, zero fresh/reserved/locked seeds touched):**
- **`20 ms` bin `PFC` `GO` PSTH (`0..320 ms`, `combined_20`):**
  `BINS_FULL_GO = [0.0, 0.0, 0.0, 0.0, 3.16, -1.53, 5.42, 4.72, 3.61, 6.18, -0.31, -0.49, -0.42, -0.59, -0.42, -1.98]`
  `BINS_C0_GO   = [0.0, 0.0, 0.0, 0.0, 2.85, -2.99, 5.97, -3.37, -2.64, 3.85, 3.78, -2.15, -0.8, -1.46, -1.91, 0.24]`
  Bins `0..3` (`0..80 ms`) have 20-seed mean **`0.00 Hz`**, confirming half of the unshifted `[0, 160) ms` window preceded `PFC` stimulus arrival (`t20_PFC = 89.1 ms`).
- **Principled `lag = 4` (`[80, 240) ms == EXTRA_R3_AREA_LAG_STEPS["PFC"]`) vs unshifted `lag = 0` (`[0, 160) ms`):**

| Cohort | Lag (`ms`) | `PFC GO` (`p_sf`) | `GO_on_B` (`p_sf`) | `C0 GO` | `Full − C0` (`n_pos`, `p_sf`) |
|---|---|---:|---:|---:|---:|
| `v1_spent` (`n = 10`) | `0` (`[0, 160)`) | `+1.519` (`0.00195`) | `+2.378` | `-0.122` | `+1.641` (`10/10`, `0.00195`) |
| `v1_spent` (`n = 10`) | **`4` (`[80, 240)`)** | **`+2.908`** (`0.00195`) | **`+3.142`** (`0.00195`) | `+0.148` | **`+2.760`** (`9/10`, `0.00586`) |
| `v2_spent` (`n = 10`) | `0` (`[0, 160)`) | `+1.424` (`0.00391`) | `+2.708` | `+0.738` | `+0.686` (`7/10`, `0.12500`) |
| `v2_spent` (`n = 10`) | **`4` (`[80, 240)`)** | **`+2.283`** (`0.00391`) | **`+3.646`** (`0.00586`) | `+1.181` | **`+1.102`** (`9/10`, `0.03516`) |
| `combined_20` (`n = 20`) | **`4` (`[80, 240)`)** | **`+2.595`** (`3.81e-6`) | **`+3.394`** (`5.72e-6`) | `+0.664` | **`+1.931`** (`18/20`, `0.00030`) |

*Note on non-cherry-picking:* `lag = 2` (`[40, 200) ms`) showed higher empirical SNR on spent seeds (`combined_20 F−C0 = +2.235, 19/20, p = 3.81e-6`), but is **explicitly rejected** in favor of the a-priori `Extra R2 v1` latency-derived `lag = 4` (`EXTRA_R3_AREA_LAG_STEPS["PFC"] == e_lag_steps`).

## 2. Qualification Gates (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

Identical thresholds to `Extra R4 v1/v2` (`SPEC_EXTRA_R4_GLO.md`), `LR4-G1..LR4-G6`, and `MR4-G1..MR4-G6`:
- `ER4-G1_parity_psth_aborts_and_zero_leak`
- `ER4-G2_admissibility_bounds_and_stationarity`
- `ER4-G3_continuous_16s_fixation`
- `ER4-G4_glo_dissociation_and_necessity` (`G4a and G4b and G4c and G4d`)
- `ER4-G4a_context_yhat_dissociation` (`yhat_A > 0.30`, `yhat_B > 0.30`, `>= 8/10`, `p_sf < 0.05`)
- `ER4-G4b_local_oddball_and_sstd` (`V1 LO_mean > 1.0`, `Full − NoSTD > 0.5`, `p_sf < 0.05`)
- `ER4-G4c_global_oddball_and_ctx` (`PFC GO_mean > 1.0`, `GO_on_B > 1.0`, `Full − C0 > 0.8`, `p_sf < 0.05`)
- `ER4-G4d_surprise_current_dissociation` (`e_B > 0.15`, `e_A > 0.05`, `p_sf < 0.05`, `[80, 240) ms`, `e_lag_steps = 4`)
- `ER4-G5_ephaptic_dt_and_determinism` (`dt = 0.05 ms` on `[17361, 17362]`; repeat `seed = 17361` `max_rel_diff <= 0.01`)
- `ER4-G6_visualizations_generated` (exact `{"V0","V1","V2","V3"}` PNGs `> 1000 B`, relative paths, Tol wine `#882255` for `TE`, `V3` suptitle matching final `passed`)

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16.6 s` non-reset `GLO` dissociation on `10` laminar `AdexEph TFNE` areas (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `kp = 320.0`, `mg = 0.20`, `e_lag_steps = 4`, `ev_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS`, `max_total_s = 30.6 s`). Preserves `Extra R4 v1` (`aee68dc0`) and `v2` (`bc3f54ed`) immutably. Zero threshold relaxation; unshifted `[0, 160) ms` `e_p4` and `PFC` `GO` / `Full − C0` are reported alongside. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

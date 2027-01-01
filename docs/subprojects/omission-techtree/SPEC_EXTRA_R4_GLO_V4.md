# Pre-Execution Specification: Tier 4 `Extra` — Rung 4 `v4` (`fixation glo`, `n = 20` Power-Only Replication)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Extra R4 v3` (`aff7d475`, `PARTIAL_NEGATIVE`, `8/10` gate keys, `210/210` main + `8/8` `dt = 0.05` completed, `0/218` aborts, `H×O = +2.188 Hz [p = 0.001953]`, `PFC GO = +3.003 Hz [10/10]`, sole miss `ER4-G4d` `e_A = +0.0480, p = 0.144531`) · `Extra R4 v2` (`bc3f54ed`, `8/10`) · `Extra R4 v1` (`aee68dc0`, `9/10`)  
**Precedent:** `Large R6 v5` (`n = 20 -> 40` power-only replication on fresh disjoint seeds with zero model/parameter/threshold changes).  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in both main runner and spawn workers, `build_adexeph_network("extra")`, `N = 450` = `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint overflow dev seeds **`EXTRA_R4_V4_DEV_SEEDS_20 = [17371..17390]`** (`dt = 0.05 ms` on `[17371, 17372]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, `R3 v1` `[17141..17160]`, `R4 v1` `[17161..17170]`, and `R1 v2`/`R3 v2`/`R3 v3`/`R4 v2`/`R4 v3` `[17301..17370]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r4_glo_v4.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r4_v4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Cross-Cohort Power Justification

**Single principal delta vs `Extra R4 v3` (`aff7d475`):**
- **Fresh-cohort sample size only: `n = 10 -> 20`** (`EXTRA_R4_V4_DEV_SEEDS_20 = [17371..17390]`, `420` main + `8` `dt = 0.05 ms` = `428` total trials).
- **Zero neural, circuit, synaptic, controller, timeout, lag, or gate-threshold changes:** `EXTRA_R4_V4_PARAMS == EXTRA_R4_V3_PARAMS` (`kp = 320.0`, `mg = 0.20`, `acq_margin_s = 14.0`, `max_total_s = 30.6 s`, `e_lag_steps = 4`, `ev_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS`).
- **Performance safeguard:** Uses local `_summarize_extra_glo_arm` / `_paired_diff_vec_fast` calling vectorized `_exact_sign_flip_p_fast` (verified bit-exact parity vs `lite_r4_glo._summarize_glo_arm` / `_paired_diff_vec`) so exact `2^20` sign-flip tests run in seconds without editing immutable `lite_r4_glo.py`.
- **Minor cosmetic fix:** Bumps `V2` top title `pad = 28` (resolving `v3` critic P2-3 spacing) and adds `n = 20` to `V3` suptitle.

**Empirical power basis across `30` independent fresh seeds (`v1 + v2 + v3`, identical `kp = 320, mg = 0.20, e_lag = 4`; `v1` used `max_total_s = 23.6 s` vs `v2`/`v3` `30.6 s`, and `v3` added `ev_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS`, which does not affect `e_p4`):**

| Cohort | Seeds | `e_A` (mean, `n_pos`, `p_sf`) | `e_B` (mean, `n_pos`, `p_sf`) |
|---|---|---:|---:|
| `Extra R4 v1` (`aee68dc0`) | `[17161..17170]` | `+0.0917` (`10/10`, `0.001953`) | `+0.1985` (`10/10`, `0.001953`) |
| `Extra R4 v2` (`bc3f54ed`) | `[17351..17360]` | `+0.0839` (`10/10`, `0.001953`) | `+0.1632` (`9/10`, `p_sf = 0.007813`) |
| `Extra R4 v3` (`aff7d475`) | `[17361..17370]` | `+0.0480` (`8/10`, `min = -0.1420`, `0.144531`) | `+0.2938` (`10/10`, `0.001953`) |
| **3-cohort mean (`n = 30`)** | disjoint fresh | **`+0.0745`** (`+49.1%` above `0.05`) | **`+0.2185`** (`+45.7%` above `0.15`) |

## 2. Qualification Gates (`ER4-G1..ER4-G6`, All 10 Keys, Strictly Unrelaxed)

Identical numeric thresholds to `Extra R4 v1–v3`, `LR4-G1..LR4-G6`, and `MR4-G1..MR4-G6`, with proportional count gates matching `R3`/`R5`:
- `ER4-G1_parity_psth_aborts_and_zero_leak` (`total_aborts == 0`, `all_psth_complete`, `leak == 0.0`)
- `ER4-G2_admissibility_bounds_and_stationarity`
- `ER4-G3_continuous_16s_fixation` (`n_completed >= ceil(0.9 * n) = 18/20`, `active_err < 0.50`)
- `ER4-G4_glo_dissociation_and_necessity` (`G4a and G4b and G4c and G4d`)
- `ER4-G4a_context_yhat_dissociation` (`yhat_A > 0.30`, `yhat_B > 0.30`, `>= ceil(0.8 * n) = 16/20`, `p_sf < 0.05`)
- `ER4-G4b_local_oddball_and_sstd` (`V1 LO_mean > 1.0`, `Full − NoSTD > 0.5`, `p_sf < 0.05`)
- `ER4-G4c_global_oddball_and_ctx` (`PFC GO_mean > 1.0`, `GO_on_B > 1.0`, `Full − C0 > 0.8`, `p_sf < 0.05`)
- `ER4-G4d_surprise_current_dissociation` (`e_B > 0.15`, `e_A > 0.05`, `p_sf < 0.05`, `[80, 240) ms`, `e_lag_steps = 4`)
- `ER4-G5_ephaptic_dt_and_determinism` (`dt = 0.05 ms` on `[17371, 17372]`; repeat `seed = 17371` `max_rel_diff <= 0.01`)
- `ER4-G6_visualizations_generated` (exact `{"V0","V1","V2","V3"}` PNGs `> 1000 B`, relative paths, Tol wine `#882255` for `TE`, `V3` suptitle matching final `passed`)

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16.6 s` non-reset `GLO` dissociation on `10` laminar `AdexEph TFNE` areas (`N = 450`, `n = 20`, `dt = 0.1 ms`, `jaxfne==0.5.20`, `kp = 320.0`, `mg = 0.20`, `e_lag_steps = 4`, `ev_area_lag_steps = EXTRA_R3_AREA_LAG_STEPS`, `max_total_s = 30.6 s`). Preserves `Extra R4 v1–v3` immutably. Zero threshold relaxation; unshifted `[0, 160) ms` `e_p4` and `PFC` `GO` / `Full − C0` are reported alongside. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.

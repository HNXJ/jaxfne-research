# Pre-Execution Specification: Tier 4 `Extra` — Rung 3 `v2` (`fixation longterm habituation`, `r1.motor_gain = 0.25`, `n = 20`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Extra R3 v1` (`6b7c44ec`, `PARTIAL_NEGATIVE` preserved: `4/6` top-level / `6/9` gate keys PASS; `0/80` sSTD/`α=0` aborts, `2/40` `C0` aborts, `10/10` `G4a/G4b` PASS, `9/10` `G4c` PASS [`PFC rec = +1.83 Hz, p_sf = 0.052887`])  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in main runner; `build_adexeph_network("extra")`, `N = 450`, `10` areas, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R3_V2_DEV_SEEDS_20 = [17311..17330]`** (`dt = 0.05 ms` on `[17311..17313]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, `R3 v1` `[17141..17160]`, and `R1 v2` overflow `[17301..17310]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r3_lthab_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r3_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & Spent-Seed Diagnostic Basis

**Single principal delta relative to `Extra R3 v1` (`6b7c44ec`):**
- **`r1.motor_gain`: `0.30 -> 0.25`** (`EXTRA_R3_V2_PARAMS = LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.25), flash_pA=250.0)`).
- Strictly unchanged vs `v1`: `kp_sens_pA = 320.0`, `kd_sens_pA = 55.0`, `flash_pA = 250.0 pA`, `u_dep = 1.20 /(Hz·s)`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`, `evoked_window_steps = 6` (`120 ms`), `EXTRA_R3_AREA_LAG_STEPS`, all other `LiteR1Params`, and all `9` `ER3-G1..ER3-G6` gate thresholds.

**Two-stage spent-seed diagnostic on `v1` cohort `[17141..17160]` (zero fresh seeds touched; `elapsed = 1786.7 s`):**
- Stage 1 screened `C0` + `no_flash_c0` (`40` trials/candidate) across three single `r1` deltas; all three achieved `0/40` `C0` aborts (`psth_complete = True`) and advanced to Stage 2 (`hab_full` + `no_flash_hab`, `40` trials/candidate).
- All three achieved `0/80` aborts and `exact_G4 = True` (`10/10` areas on `G4a`, `G4b`, `G4c`, `PFC rec_p_sf < 0.0003`):

| Candidate | Single Delta vs `v1` | Aborts (`/80`) | `comp` | `hab_err` ↓ | `maxR` | `|statE|` | `min_hd` (`n_pos`) ↑ | `min_diff` (`max_p`) ↑ | `PFC rec` (`n_pos`, `p_sf`) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **`mg025`** | **`motor_gain: 0.30 → 0.25`** | **`0`** | **`20/20`** | **`0.1902`** | `12.70` | `0.049` | **`4.75` (`19/20`)** | **`+4.97` [`V1`] (`max_p=3.43e-5` [`V4`])** | `2.49 Hz` (`15/20`, `2.75e-4`) |
| `kd070` | `kd_sens_pA: 55 → 70` | `0` | `20/20` | `0.2283` | `12.67` | `0.056` | `4.23` (`18/20`) | `+3.97` (`5.57e-4`) | **`3.35 Hz`** (`16/20`, **`1.68e-4`**) |
| `kp260` | `kp_sens_pA: 320 → 260` | `0` | `20/20` | `0.2343` | `12.62` | `0.024` | `4.19` (`18/20`) | `+3.37` (`1.46e-3`) | `3.06 Hz` (`17/20`, `1.83e-4`) |

- **Selection rationale:** `mg025` continues the delayed-loop damping lineage (`0.45 → 0.35 → 0.30 → 0.25`), achieves the lowest `hab_err` (`0.1902`), strongest `min_hd` (`4.75 Hz`, `19/20`), strongest `min_diff` (`+4.97 Hz`, `max_p = 3.43e-5`), and `182×` margin below `0.05` on `PFC rec_p_sf` (`2.75e-4`), while avoiding `kd_sens_pA` changes that showed U-shaped sensitivity in earlier `Extra R1` diagnostics. All spent-seed metrics are strictly diagnostic; formal qualification runs exclusively on the unseen cohort `[17311..17330]`.

## 2. Qualification Gates (`ER3-G1..ER3-G6`, All 9 Keys Strictly Unrelaxed)

Identical to `SPEC_EXTRA_R3_LTHAB.md` (`ER3-G1..ER3-G6`, `n = 20`, `h_drop_n_pos >= 18/20`, `total_aborts == 0`, `all 10/10 areas` on `G4a/G4b/G4c`, `dt = 0.05 ms` on `[17311..17313]`, `repeat <= 0.01`, exact `{"V0","V1","V2","V3"}` PNG `> 1000 B` check).

## 3. Mechanistic Scope & Boundary

Preserves `Extra R3 v1` (`6b7c44ec`) `PARTIAL_NEGATIVE` receipt and figures immutably. Does not retroactively modify `Extra R1 v1/v2` or `Extra R2 v1` (`motor_gain = 0.45`). Joint single-configuration qualification across all 8 rungs belongs to post-`32/32` unified consolidation.

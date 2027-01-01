# Pre-Execution Specification: Tier 4 `Extra` — Rung 3 `v3` (`fixation longterm habituation`, `r1.motor_gain = 0.20`, `n = 20`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seals:** `Extra R3 v1` (`6b7c44ec`, `PARTIAL_NEGATIVE`, `4/6` top-level / `6/9` keys, `2/40` `C0` aborts, `PFC rec p_sf = 0.052887`) · `Extra R3 v2` (`c40f15c1`, `PARTIAL_NEGATIVE`, `4/6` top-level / `6/9` keys, `119/120` clean, sole abort `seed 17317` `hab_full` causing missing `F_rec = NaN`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache enabled before importing `adexeph_tfne`/`jax` in main runner; `build_adexeph_network("extra")`, `N = 450`, `10` areas, `eph_cross_area_edges = 0`, `7820` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R3_V3_DEV_SEEDS_20 = [17331..17350]`** (`dt = 0.05 ms` on `[17331..17333]`; strictly disjoint from `R1 v1` `[17101..17110]`, `R2 v1` `[17111..17120]`, locked confirmatory `[17127..17134]` + `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, diagnostic `[17135..17138]`, `R3 v1` `[17141..17160]`, `R1 v2` `[17301..17310]`, and `R3 v2` `[17311..17330]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r3_lthab_v3.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r3_v3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `zero_omissions_verified = true` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta & 40-Seed Spent-Seed Stability-Margin Evidence

**Single principal delta relative to `Extra R3 v2` (`c40f15c1`):**
- **`r1.motor_gain`: `0.25 -> 0.20`** (`EXTRA_R3_V3_PARAMS = LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20), flash_pA=250.0)`).
- Strictly unchanged vs `v2`: `kp_sens_pA = 320.0`, `kd_sens_pA = 55.0`, `flash_pA = 250.0 pA`, `u_dep = 1.20 /(Hz·s)`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`, `evoked_window_steps = 6` (`120 ms`), `EXTRA_R3_AREA_LAG_STEPS`, all other `LiteR1Params`, and all `9` `ER3-G1..ER3-G6` gate thresholds.

**Stage 1 — 6 hard spent seeds (`[17317, 17316, 17328, 17150, 17142, 17141]`, `24` trials/candidate):**
- `v2_ref` (`mg=0.25, kd=55`): reproduced `ab = 1/24` (`worst_r = 1.0940`, `exc = ['17317']`, `hab_err = 0.2141`).
- `kd085` (`kd=85`): `ab = 0/24`, `worst_r = 0.9992`, `hab_err = 0.2056`.
- `mg020` (`mg=0.20`): `ab = 0/24`, `worst_r = 0.9986`, `hab_err = 0.2295`.
- `kd070` (`kd=70`): `ab = 0/24`, `worst_r = 0.9995`, `hab_err = 0.2314`.
- `kp260` (`kp=260`): `ab = 0/24`, `worst_r = 0.9968`, `hab_err = 0.2474`.

**Stage 2 — 40-seed spent-cohort stress test (`[17141..17160] + [17311..17330]`, `160` trials/candidate, `elapsed = 2338.7 s`, zero fresh seeds touched):**

| Candidate | Aborts (`/160`) | `worst_settle` (`< 0.90` after `r<=0.60` entry) | `err40` | `v1` `[17141..17160]` `G4` | `v2` `[17311..17330]` `G4` | Eligible |
|---|---:|---:|---:|---|---|---|
| `kd085` (`kd=85`) | `0` | `0.8182` (`v1`), `0.7407` (`v2`) | `0.2043` | `True` (`PFC rec=+2.96 Hz, p=2.23e-4`) | `False` (`min_hd_n_pos=16/20 < 18`; `g4b/g4c=True`, `PFC=+3.28 Hz, p=7.63e-4`) | `False` |
| **`mg020` (`mg=0.20`)** | **`0`** | **`0.8759`** (`v1`), **`0.8062`** (`v2`) | **`0.2171`** | **`True`** (`min_f1=14.95`, `min_hd=3.73 [18/20]`, `min_diff=+3.28 [max_p=1.80e-3]`, **`PFC rec=+3.34 Hz, p=1.91e-5`**) | **`True`** (`min_f1=15.51`, `min_hd=4.43 [19/20]`, `min_diff=+4.97 [max_p=3.05e-5]`, **`PFC rec=+3.90 Hz, p=7.63e-6`**) | **`True`** |

- **Metric refinement note (H2 traceability):** Stage 2 replaced the raw entry-anchored `worst_max_r_after_acq < 0.90` check noted in `SYNTHESIS_EXTRA_R3_LTHAB_V2.md` (which inherently reads `0.9995` for `kd085` and `0.9997` for `mg020` because it includes the first boundary-crossing step at `r <= 1.0`) with `worst_max_r_after_settle < 0.90` measured after entering `r <= 0.60`. All `320` trials across both candidates had `0` post-acquisition excursions (`r > 1.0`).
- **Selection rationale:** `mg020` (`r1.motor_gain: 0.25 -> 0.20`) is the sole candidate passing `0/160` aborts, `worst_max_r_after_settle < 0.90`, and exact `G4a/G4b/G4c` on **both** independent `20`-seed spent sub-cohorts simultaneously, with `PFC rec_p_sf` **2,600×–6,500×** below `0.05` (`1.91e-5`, `7.63e-6`). It continues the delayed-loop damping lineage (`0.45 → 0.35 → 0.30 → 0.25 → 0.20`) required across the 10-area (`~89 ms`) feedforward chain. Formal qualification runs exclusively on the unseen cohort `[17331..17350]`.

## 2. Qualification Gates (`ER3-G1..ER3-G6`, All 9 Keys Strictly Unrelaxed)

Identical to `SPEC_EXTRA_R3_LTHAB.md` / `SPEC_EXTRA_R3_LTHAB_V2.md` (`n = 20`, `total_aborts == 0`, `h_drop_n_pos >= 18/20`, all `10/10` areas on `G4a/G4b/G4c`, `dt = 0.05 ms` on `[17331..17333]`, `repeat <= 0.01`, exact `{"V0","V1","V2","V3"}` PNG `> 1000 B` check).

## 3. Mechanistic Scope & Boundary

Preserves `Extra R3 v1` (`6b7c44ec`) and `Extra R3 v2` (`c40f15c1`) `PARTIAL_NEGATIVE` receipts and figures immutably. Does not retroactively modify `Extra R1 v1/v2` or `Extra R2 v1` (`motor_gain = 0.45`). Joint single-configuration qualification across all 8 rungs belongs to post-`32/32` unified consolidation.

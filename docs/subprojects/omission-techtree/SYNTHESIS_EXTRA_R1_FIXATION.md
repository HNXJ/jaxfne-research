# Synthesis: Tier 4 `Extra` — Rung 1 (`fixation task`, 10 Areas, `N = 450`) `v1` — `PARTIAL_NEGATIVE`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`5/6` gates PASS; `ER1-G3_autonomous_fixation` FAILED at `mean_active_error = 0.5121 >= 0.50`, preserved immutably; `10/10` completed, `0` aborts, `dt = 0.05` `completed = true`, `NO_NONFINITE`).  
**Pre-exec freeze SHA:** `a637e1e1` (pushed to `dev` prior to run; pre-exec critic `ACCEPT_WITH_NOTES 92/100`, P1 import-order fix and P2s applied)  
**Parent seal:** `Large R8 v1` `QUALIFIED` (`7558f829`, completes Tier 3 `Large` `8/8`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r1_fixation_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r1_fixation_v1.json) (`elapsed_s = 63.01 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R1_DEV_SEEDS_10 = [17101..17110]` (locked confirmatory `[17127..17134]` untouched)  
**Parameters:** Pure zero-shot `LiteR1Params()` (`dt_ms = 0.1`, `alpha_eph = 0.02`, `motor_gain = 0.45`, `kp_sens_pA = 180.0`, `kd_sens_pA = 55.0`).  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` ephaptic pairs).

## 1. Gate Summary (`ER1-G1..ER1-G6`, Exact Unchanged `R1`/`MR1`/`LR1` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `ER1-G1_alpha0_bitwise_parity` | `PASS` | `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, all 4 checks `0.0`, `eph_cross_area_edges = 0` (`7820` pairs) |
| `ER1-G2_physiological_admissibility` | `PASS` | `all_finite = true`, `max_cell_rate_hz = 14.78 Hz` (`< 80.0`), all 10 areas `E ∈ [5.56, 7.86] Hz`, `PV ∈ [7.47, 10.09] Hz` |
| `ER1-G3_autonomous_fixation` | **`FAIL`** | `succ = 10/10` (`1.00 >= 0.90`), `n_beat_zero = 10/10` (`p_sf = 0.001953`), `n_beat_shuf = 10/10` (`p_sf = 0.001953`), **but `mean_active_error = 0.5121 >= 0.50`** (`95% t₉ CI [0.4363, 0.5880]`, `min = 0.3766`, `max = 0.6837`) |
| `ER1-G4_ephaptic_diagnostic_recorded` | `PASS` | `alpha = 0.02` vs `alpha = 0.0` paired contrast recorded (see §2) |
| `ER1-G5_dt_robustness_and_determinism` | `PASS` | `dt = 0.05` (`seed 17101`): `completed = true`, `all_finite = true`, `err = 0.4846`, `max_cell_rate_hz = 14.86 Hz`; repeat `max_rel_diff = 0.0` (`<= 0.01`) |
| `ER1-G6_visualizations_generated` | `PASS` | All 4 PNGs (`V0–V3`) verified (`st_size > 1000 B`, exact keyset `{"V0","V1","V2","V3"}`) |

## 2. Primary Mechanistic Finding: 10-Area Ephaptic Synchronization Penalty

| Arm (`n = 10` seeds) | Completed | `mean_active_error` (`95% t₉ CI`) | `final_radius` (`95% t₉ CI`) |
|---|---:|---:|---:|
| **`Extra` (`α = 0.02`)** | `10/10` | **`0.5121`** (`[0.4363, 0.5880]`) | `0.2511` (`[0.1514, 0.3509]`) |
| **`Extra` (`α = 0.00`)** | `10/10` | **`0.4218`** (`[0.3546, 0.4890]`) | `0.1675` (`[0.0869, 0.2481]`) |
| `Case2PD` ref | `10/10` | `0.4173` (`[0.4173, 0.4173]`) | `0.0128` (`[0.0128, 0.0128]`) |
| `ZeroAction` | `0/10` | `3.5000` (`[3.5000, 3.5000]`) | `3.5000` (`[3.5000, 3.5000]`) |
| `ShuffledCase2` | `0/10` | `11.5497` (`[10.8831, 12.2163]`) | `11.1511` (`[10.2091, 12.0930]`) |

- **Paired ephaptic contrast (`α = 0.02 − α = 0.00`, `n = 10`):**
  - `active_err_diff = +0.0903` (`95% t₉ CI [-0.0123, +0.1929]`, `p_sf = 0.087891`).
  - `mean_e_rate_diff = +1.7556 Hz` (`95% t₉ CI [+1.5483, +1.9629]`, `p_sf = 0.001953`).
  - `v_pairwise_corr_diff = +0.0710` (`95% t₉ CI [+0.0509, +0.0911]`, `p_sf = 0.001953`).
- **10-area laminar firing rates (`α = 0.02`, `n = 10`):** `V1 (5.56 E / 10.09 PV)`, `V2 (6.45 / 8.06)`, `V4 (6.80 / 7.73)`, `MT (7.07 / 7.64)`, `TEO (7.27 / 7.58)`, `TE (7.50 / 7.47)`, `LIP (7.60 / 7.51)`, `7A (7.61 / 7.57)`, `FEF (7.70 / 7.64)`, `PFC (7.86 / 7.66)` Hz.
- **Cross-tier scaling & mechanistic caveat (inferred / multi-factor):** With identical zero-shot `LiteR1Params()`, `mean_active_error` rises monotonically from `Mid` (5 areas: `0.4560`) to `Large` (7 areas: `0.4938`) to `Extra` (10 areas: `0.5121` at `α = 0.02`), whereas removing lateral ephaptic coupling (`α = 0.0`) restores mean error to **`0.4218`** (nearly matching analytic `Case2PD`, `0.4173`; `2/10` seeds at `α = 0.0` vs. `6/10` at `α = 0.02` are `>= 0.50`). Because `active_err_diff = +0.0903` spans zero (`95% t₉ CI [-0.0123, +0.1929]`, `p_sf = 0.087891`, `8/10 > 0`) and `α = 0.02` shifts both `mean_e_rate` (`+1.76 Hz`) and `mean_pv_rate` (`1.97 → 7.90 Hz`) alongside `v_pairwise_corr` (`+0.0710`), the `ER1-G3` miss is best attributed to a multi-factor operating-point/synchrony shift across the 9-hop hierarchy rather than a single isolated mechanism (note also chaotic trajectory sensitivity: `seed 17101` `dt = 0.05` `err = 0.4846` vs. `dt = 0.1` `err = 0.3825`). All `10/10` trials still complete and beat `ZeroAction` and `ShuffledCase2` `10/10`.
- **Pre-registered next step:** Preserve `v1` immutably; open a single-delta **`Extra R1 v2`** on fresh disjoint seeds `[17301..17310]` (diagnostic screening on `[17135..17138]` before freezing — e.g., testing controller gain/damping with `α = 0.02` kept intact, rather than relaxing `0.50` or dropping `α`).

## 3. Visual Inspection Notes & Mechanistic Scope Boundary

- **Visual inspection (1-based panel labels):** `V0` renders all 10 cortical areas legibly (`0 cross-area / 7820 pairs`); minor cosmetic item: the `PV (90)` legend entry in `V0` Panel 2 slightly touches the bottom-right `PFC(D)` dot (`x = 45 mm, z = 800 µm` — shift legend in `v2`/`R2`). `V1` (`pad = 26`) and `V3` Panel 2 (`pad = 24`) place legends cleanly above the axes with zero `PFC` overlap. `V2` shows smooth radial convergence (`seed 17101`, `r = 3.5 -> 0.12 -> 0.27`) across all 10 areas. For `v2`, add a zoomed inset on `V3` Panel 1 so the first three arms vs. `0.50` threshold are immediately legible beside `ShuffledCase2` (`11.55`).
- **Mechanistic boundary:** Evaluates pure spiking closed-loop 2D fixation under zero-shot `LiteR1Params()` in a 10-area laminar `AdexEph TFNE` hierarchy (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Does not establish task-level oddball/omission/memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/extra_r1_v0_schematic.png`](figures/extra_r1_v0_schematic.png)
- `V1`: [`figures/extra_r1_v1_spont_raster.png`](figures/extra_r1_v1_spont_raster.png)
- `V2`: [`figures/extra_r1_v2_closed_loop.png`](figures/extra_r1_v2_closed_loop.png)
- `V3`: [`figures/extra_r1_v3_atlas.png`](figures/extra_r1_v3_atlas.png)

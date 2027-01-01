# Pre-Execution Specification: Tier 4 `Extra` — Rung 1 (`fixation task`, 10 Areas, `N = 450`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Large R8 v1` `QUALIFIED` (`7558f829`, completes Tier 3 `Large` `8/8` and unlocks Tier 4 `Extra`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA compilation cache via `jomission.harness.compile_cache.enable_xla_cache()`, `build_adexeph_network("extra")`, `N = 450`, `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`, `eph_kernel_pairs = 7820`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R1_DEV_SEEDS_10 = [17101..17110]`** (within `extra` namespace `[17100..17899]`; strictly disjoint from diagnostic `[17135..17138]` and locked confirmatory `[17127..17134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r1_fixation_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Zero-Shot Transfer from `Lite`/`Mid`/`Large R1` (`LiteR1Params()`)

- **Model parameters:** 100% frozen `LiteR1Params()` (`dt_ms = 0.1`, `alpha_eph = 0.02`, `motor_gain = 0.45`, `kp_sens_pA = 180.0`, `kd_sens_pA = 55.0`) transferred zero-shot to 10-area `Extra` (`N = 450`) to preserve exact cross-tier comparability (`3 → 5 → 7 → 10` areas).
- **Pre-exec 2-seed pilot (`[17135, 17136]`, `20.29 s`, `jaxfne==0.5.20`, `xla_cache_enabled = true`):**
  - `alpha0_parity`: `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, `dv_alpha0_vs_ref = 0.0`, `dv_alpha0_jit_vs_native = 0.0`, `dv_alpha02_jit_vs_native = 0.0`, `dv_chunked_vs_unsegmented = 0.0`, `eph_cross_area_edges = 0` (`passed = true`).
  - `spont_1s` (`seed = 17135`): `all_finite = true`, `max_cell_rate_hz = 13.0 Hz`, `V_mV_corr = 0.3731`.
  - `17135` (`alpha = 0.02`): `completed = true`, `all_finite = true`, `mean_active_error = 0.4639`, `final_radius = 0.2933`, `max_cell_rate_hz = 13.93 Hz` (`E: 5.88–8.00 Hz`, `PV: 7.34–10.16 Hz` across all 10 areas).
  - `17136` (`alpha = 0.02`): `completed = true`, `all_finite = true`, `mean_active_error = 0.4945`, `final_radius = 0.1530`, `max_cell_rate_hz = 13.33 Hz` (`E: 5.29–7.46 Hz`, `PV: 7.47–9.93 Hz` across all 10 areas).
  - `mean_active_error_alpha002 = 0.4792` (**near-threshold:** both seeds are `< 0.50` `ER1-G3` gate, though above the `< 0.46` pilot margin; expected from 9-hop feedforward latency).
  - `17135` (`alpha = 0.0`): `completed = true`, `all_finite = true`, `mean_active_error = 0.4279`, `max_cell_rate_hz = 7.30 Hz`.
  - `dt = 0.05` (`17135`): `completed = true`, `all_finite = true`, `mean_active_error = 0.4659`, `max_cell_rate_hz = 13.67 Hz`.
- **Pre-registered fallback:** If `v1` fails `ER1-G3` (e.g., `mean_active_error >= 0.50`, `succ < 0.90`, or `< 10/10` vs. controls) across `[17101..17110]`, preserve `v1` immutably as `PARTIAL_NEGATIVE` documenting the 9-hop latency ceiling and open a single-delta `v2` on fresh disjoint seeds `[17301..17310]`.

## 2. Qualification Gates (`ER1-G1..ER1-G6`, Exact Unchanged `R1`/`MR1`/`LR1` Thresholds)

| Gate | Requirement |
|---|---|
| `ER1-G1_alpha0_bitwise_parity` | `alpha=0` parity `passed = true` AND `eph_cross_area_edges == 0` |
| `ER1-G2_physiological_admissibility` | `all_finite = true`, `max_cell_rate_hz < 80 Hz`, area means `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz` across all 10 areas |
| `ER1-G3_autonomous_fixation` | `succ >= 0.90`, `mean_active_err < 0.50`, beats `ZeroAction` and `ShuffledCase2` on `10/10` seeds |
| `ER1-G4_ephaptic_diagnostic_recorded` | `alpha = 0.02` vs `alpha = 0.0` paired contrast recorded |
| `ER1-G5_dt_robustness_and_determinism` | `dt = 0.05` finite/completed/`< 80 Hz`, repeat `max_rel_diff <= 0.01` |
| `ER1-G6_visualizations_generated` | 10-area `V0–V3` PNGs generated and verified (`st_size > 1000 B`) with relative paths |

## 3. Visualization Upgrades & Mechanistic Scope Boundary

- **Visualizations (1-based panel labels):** `V1` places its `E (360) / PV (90)` legend above the axes (`bbox_to_anchor=(1.0, 1.01)`, `pad=26`), and `V3` Panel 2 places its `E / PV` bar legend above the axes (`pad=24`), preventing `PFC` overlap across 10 areas. `V0` uses `figsize=(15.8, 4.2)` to keep all 10 area boxes legible.
- **Mechanistic boundary:** Evaluates pure spiking closed-loop 2D fixation transfer to a 10-area laminar `AdexEph TFNE` hierarchy (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Establishes within-model autonomous control admissibility — not task-level oddball/omission/memory capability, biophysical uniqueness, or biological validation.

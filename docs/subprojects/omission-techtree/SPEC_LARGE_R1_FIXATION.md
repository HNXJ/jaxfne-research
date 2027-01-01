# Pre-Execution Specification: Tier 3 `Large` — Rung 1 (`fixation task`, 7 Areas, `N = 315`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Mid R8` `QUALIFIED` (`b8c85713`, completes Tier 2 `Mid` `8/8`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA compilation cache via `jomission.harness.compile_cache.enable_xla_cache()`, `build_adexeph_network("large")`, `N = 315`, `252 E + 63 PV`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`, `eph_kernel_pairs = 5474`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R1_DEV_SEEDS_10 = [16101..16110]`** (within `large` namespace `[16100..16899]`; strictly disjoint from diagnostic `{16135, 16136}` and locked confirmatory `[16127..16134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r1_fixation_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Zero-Shot Transfer from `Lite`/`Mid R1` (`LiteR1Params()`)

- **Model parameters:** 100% frozen `LiteR1Params()` transferred zero-shot to 7-area `Large` (`N = 315`).
- **Pre-exec 2-seed smoke & pilot (`[16135, 16136]`, `13.27 s`, `jaxfne==0.5.20`, `cache_enabled=True`):**
  - `alpha0_parity`: `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, all 4 checks `0.0` (`passed=True`).
  - `spont_1s`: `all_finite = True`, `max_rate = 15.0 Hz`.
  - `16135`: `completed = True`, `err = 0.4042`, `max_rate = 14.03 Hz` (`E: 5.53–7.80 Hz`, `PV: 6.99–9.63 Hz` across all 7 areas).
  - `16136`: `completed = True`, `err = 0.4828`, `max_rate = 13.51 Hz`.
  - `16135 (alpha=0.0)`: `err = 0.3484`.
  - `dt=0.05 (16135)`: `completed = True`, `all_finite = True`, `err = 0.4057`, `max_rate = 13.48 Hz`.

## 2. Qualification Gates (`LR1-G1..LR1-G6`, Exact `MR1`/`R1` Thresholds)

| Gate | Requirement |
|---|---|
| `LR1-G1_alpha0_bitwise_parity` | `alpha=0` parity `passed=True` AND `eph_cross_area_edges == 0` |
| `LR1-G2_physiological_admissibility` | `all_finite=True`, `max_cell_rate < 80 Hz`, area means `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz` across all 7 areas |
| `LR1-G3_autonomous_fixation` | `succ >= 0.90`, `mean_active_err < 0.50`, beats `ZeroAction` and `ShuffledCase2` on `10/10` seeds |
| `LR1-G4_ephaptic_diagnostic_recorded` | `alpha=0.02` vs `alpha=0.0` paired contrast recorded |
| `LR1-G5_dt_robustness_and_determinism` | `dt=0.05` finite/completed/`<80 Hz`, repeat `max_rel_diff <= 0.01` |
| `LR1-G6_visualizations_generated` | 7-area `V0–V3` figures generated and saved with relative paths |

## 3. Mechanistic Scope & Boundary

Evaluates pure spiking closed-loop 2D fixation transfer to a 7-area laminar `AdexEph TFNE` hierarchy (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Establishes within-model autonomous control admissibility — not task-level oddball/omission/memory capability, biophysical uniqueness, or biological validation.

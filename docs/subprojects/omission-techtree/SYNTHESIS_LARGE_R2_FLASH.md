# Synthesis: Tier 3 `Large` — Rung 2 (`fixation flash`, 7 Areas, `N = 315`, `60 ms`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates / `9/9` gate keys PASS, `10/10` completed in `HighFlash`, `err_hf = 0.4688`, `max_cell_rate_hz = 13.97 Hz`, `repeat_diff = 0.0`, all 6 hops `p_bonf = 0.011719`)  
**Pre-exec freeze SHA:** `83ee49d6` (`origin/dev`, critic `2eecbae4` `ACCEPT 98/100`)  
**Parent seal:** `Large R1` `QUALIFIED` (`949842db`, `6/6` PASS, critic `ACCEPT 94/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r2_flash_v1.json`](../../../works/fixation-oglo/data/techtree_large_r2_flash_v1.json) (`elapsed_s = 78.15 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R2_DEV_SEEDS_10 = [16111..16120]` (locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR2-G1..LR2-G6`, Exact Frozen `MR2-G1..MR2-G6` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `LR2-G1_frozen_parity_and_preflash_zero` | `PASS` | `alpha=0` parity `passed=True`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, `high_minus_no_max_abs_hz = 0.0`, `low_minus_no_max_abs_hz = 0.0` |
| `LR2-G2_physiological_admissibility_and_recovery` | `PASS` | `all_finite = True`, `max_cell_rate_hz = 13.97 Hz`, `E ∈ [5.63, 7.61] Hz`, `PV ∈ [7.06, 9.52] Hz`, `tail_e_hz ∈ [-3.19, -2.34] Hz` |
| `LR2-G3_fixation_preservation` | `PASS` | `HighFlash`: `10/10` completed, `err_hf = 0.4688` (`< 0.55`); `HighFlash − NoFlash = +0.0142` (`CI95 [-0.0134, +0.0417]`, `p_sf = 0.275391`) |
| `LR2-G4a_evoked_propagation` | `PASS` | `evoked_e_hz` (`HighFlash`): `12.50–13.89 Hz` across all 7 areas (`10/10` positive each) |
| `LR2-G4b_ascending_latency` | `PASS` | `t20_ms = [10.8, 21.2, 30.4, 40.1, 49.4, 59.3, 67.9] ms`; all 6 hops `p_sf = 0.001953`, `p_bonf = 0.011719` |
| `LR2-G4c_contrast_monotonicity` | `PASS` | `0 < LowFlash (5.72–7.08 Hz) < HighFlash (12.50–13.89 Hz)` across all 7 areas |
| `LR2-G5_ephaptic_dt_and_determinism` | `PASS` | `dt=0.05 ms` (`16111`): `completed = True`, `err = 0.4950`, `evoked = 12.50–14.58 Hz`; repeat `max_rel_diff = 0.0` |
| `LR2-G6_visualizations_generated` | `PASS` | All 4 relative-path 7-area `V0–V3` figures saved |

## 2. Per-Area Evoked Responses & 6-Hop Latency Staircase (Verbatim)

| Area | `LowFlash` ΔE (Hz) | `HighFlash` ΔE (Hz) | `tail_e_hz` (Hz) | `t20_ms` (ms) | Hop diff (ms, `p_bonf`) |
|---|---:|---:|---:|---:|---|
| `V1` | `5.72` | `12.94` | `-2.34` | `10.8` | — |
| `V2` | `6.04` | `12.92` | `-3.02` | `21.2` | `+10.4` (`0.011719`) |
| `V4` | `6.64` | `13.52` | `-3.15` | `30.4` | `+9.2` (`0.011719`) |
| `TEO` | `6.88` | `13.75` | `-3.19` | `40.1` | `+9.7` (`0.011719`) |
| `LIP` | `7.08` | `13.89` | `-3.19` | `49.4` | `+9.3` (`0.011719`) |
| `FEF` | `6.83` | `13.68` | `-3.08` | `59.3` | `+9.9` (`0.011719`) |
| `PFC` | `6.04` | `12.50` | `-3.11` | `67.9` | `+8.6` (`0.011719`) |

## 3. Mechanistic Scope & Boundary

Evaluates pure spiking feedforward transient propagation of a `60 ms` `V1(M,E)` flash across 7 laminar `AdexEph TFNE` areas (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`) during autonomous closed-loop fixation. It establishes ascending multi-hop timing (`8.6–10.4 ms/hop`) and contrast monotonicity — not habituation, oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation. *(Minor visual note: `large_r2_v3_atlas.png` Panel B legend at `lower left` slightly overlaps the lower portion of the `V1`/`V2` bars.)*

## 4. Visualizations

- `V0`: [`figures/large_r2_v0_schematic.png`](figures/large_r2_v0_schematic.png)
- `V1`: [`figures/large_r2_v1_spont_raster.png`](figures/large_r2_v1_spont_raster.png)
- `V2`: [`figures/large_r2_v2_closed_loop.png`](figures/large_r2_v2_closed_loop.png)
- `V3`: [`figures/large_r2_v3_atlas.png`](figures/large_r2_v3_atlas.png)

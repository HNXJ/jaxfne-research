# Synthesis: Tier 3 `Large` — Rung 1 (`fixation task`, 7 Areas, `N = 315`) — `QUALIFIED`

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `10/10` completed, `mean_active_err = 0.4938`, `max_cell_rate_hz = 14.79 Hz`, `repeat_diff = 0.0`, `dt=0.05 ms` `completed = True`)  
**Pre-exec freeze SHA:** `8059d1ff` (`origin/dev`, critic `f27f9795` `ACCEPT 98/100`)  
**Parent seal:** `Mid R8` `QUALIFIED` (`b8c85713`, completes Tier 2 `Mid` `8/8`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r1_fixation_v1.json`](../../../works/fixation-oglo/data/techtree_large_r1_fixation_v1.json) (`elapsed_s = 36.19 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`)  
**Seeds:** `LARGE_R1_DEV_SEEDS_10 = [16101..16110]` (locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`5474` kernel pairs).

## 1. Gate Summary (`LR1-G1..LR1-G6`, Exact Frozen `MR1`/`R1` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `LR1-G1_alpha0_bitwise_parity` | `PASS` | `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, all 4 parity deltas `0.0`, `eph_cross_area_edges = 0` |
| `LR1-G2_physiological_admissibility` | `PASS` | `all_finite = True`, `max_cell_rate_hz = 14.79 Hz`, all 7 area means `E ∈ [5.47, 7.62] Hz`, `PV ∈ [7.33, 10.04] Hz` |
| `LR1-G3_autonomous_fixation` | `PASS` | `10/10` completed (`100%`), `mean_active_err = 0.4938` (`CI95 [0.4485, 0.5392]`, borderline `< 0.50`), beats `ZeroAction` (`3.5000`, `10/10`, `p_sf = 0.001953`) and `ShuffledCase2` (`12.0849`, `10/10`, `p_sf = 0.001953`) |
| `LR1-G4_ephaptic_diagnostic_recorded` | `PASS` | Paired `alpha=0.02 − alpha=0.0`: `active_err_diff = +0.0783` (`CI95 [+0.0052, +0.1514]`, `p_sf = 0.039063`), `mean_e_rate_diff = +1.8104 Hz` (`CI95 [+1.5803, +2.0405]`, `p_sf = 0.001953`), `v_pairwise_corr_diff = +0.0383` (`CI95 [+0.0229, +0.0538]`, `p_sf = 0.001953`) |
| `LR1-G5_dt_robustness_and_determinism` | `PASS` | `dt=0.05 ms` (`16101`): `completed = True`, `all_finite = True`, `mean_active_err = 0.3807`, `final_radius = 0.2369`; repeat `max_rel_diff = 0.0` |
| `LR1-G6_visualizations_generated` | `PASS` | All 4 relative-path 7-area `V0–V3` figures saved |

## 2. Laminar Rates (`alpha = 0.02`, `n = 10` Means) & Arms (Verbatim)

- **Area rates (`Hz`):** `V1` (`E=5.47, PV=10.04`), `V2` (`E=6.38, PV=7.98`), `V4` (`E=6.76, PV=7.58`), `TEO` (`E=7.02, PV=7.51`), `LIP` (`E=7.28, PV=7.43`), `FEF` (`E=7.52, PV=7.37`), `PFC` (`E=7.62, PV=7.33`).
- **Control arms (`mean_active_err`, `n_completed/10`):** `adexeph_alpha002` (`0.4938`, `10/10`, `final_r = 0.2314`), `adexeph_alpha000` (`0.4155`, `10/10`, `final_r = 0.1892`), `case2_pd_ref` (`0.4173`, `10/10`, `final_r = 0.0128`), `zero_action` (`3.5000`, `0/10`), `shuffled_case2` (`12.0849`, `0/10`).
- **Diagnostic findings (reported honestly):**
  1. `mean_active_err = 0.4938` satisfies `< 0.50` as a borderline 10-seed point estimate: its 95% CI upper bound (`0.5392`) crosses `0.50`, and `4/10` individual seeds (`16101, 16104, 16108, 16110`) have `mean_active_error >= 0.50` (`max = 0.6010`).
  2. Within this 7-area zero-shot transfer, lateral ephaptic voltage coupling (`alpha = 0.02 1/ms`) raises mean E rate (`+1.8104 Hz`) and pairwise V correlation (`+0.0383`) and modestly *increases* active fixation error (`+0.0783`, `p_sf = 0.039063`) relative to `alpha = 0.0`.

## 3. Mechanistic Scope & Boundary

Evaluates pure spiking closed-loop 2D fixation transfer to a 7-area laminar `AdexEph TFNE` hierarchy (`N = 315`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Establishes within-model autonomous control admissibility and baseline laminar operating point — not task-level oddball, omission, or memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/large_r1_v0_schematic.png`](figures/large_r1_v0_schematic.png)
- `V1`: [`figures/large_r1_v1_spont_raster.png`](figures/large_r1_v1_spont_raster.png)
- `V2`: [`figures/large_r1_v2_closed_loop.png`](figures/large_r1_v2_closed_loop.png)
- `V3`: [`figures/large_r1_v3_atlas.png`](figures/large_r1_v3_atlas.png)

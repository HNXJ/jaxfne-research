# Synthesis: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v3`) — **`PARTIAL_NEGATIVE`**

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`4/6` gates PASS: `LR6-G3`, `LR6-G4`, `LR6-G5`, `LR6-G6` `True`; `LR6-G1` & `LR6-G2` `False`; preserved immutably with zero threshold relaxation)  
**Pre-exec freeze SHA:** `853f670d` (parent `Large R6 v2` `PARTIAL_NEGATIVE` at `aa012727`; `v1` at `cb31d105`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Single delta vs `v2`:** `r1.kd_sens_pA: 95.0 → 70.0` (`motor_gain = 0.40`, `tau_readout_s = 0.04`, all `30` `EGMParams()` fields untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r6_fourglo_v3.json`](../../../works/fixation-oglo/data/techtree_large_r6_fourglo_v3.json) (`elapsed_s = 1252.50 s`)  
**Seeds:** `LARGE_R6_V3_DEV_SEEDS_20 = [16391..16410]` (`dt = 0.05 ms` on `[16391..16396]`; locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`LR6-G1..LR6-G6`, Exact Unchanged Thresholds)

| Gate | Status | Evidence |
|---|---|---|
| `LR6-G1_closure_determinism_firewall` | **`FAIL`** | `300/300` `dt = 0.1 ms` completed (`incomplete_by_cond = {}`), **but** `total_aborts_01 = 3` (**all in `NoSTD`**, transient aborts that re-acquired and completed, unlike `v1`'s `297/300`: `NoSTD_AAAA_rep_go: 1`, `NoSTD_DCBA_ms: 1`, `NoSTD_AAAB_std: 1`; `0/240` non-`NoSTD` aborts), `max_r50 = 0.9929`, `max_rate = 15.38 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR6-G2_adaptation_lo_sstd` | **`FAIL`** | `expch_lo_v1_ch = +3.264 Hz` (`16/20`, `p_sf = 0.000504`) passed, **but** `expch_lo_sstd_ablation = +1.736 Hz` (`14/20`, **`p_sf = 0.0716 >= 0.05`**; `Wald 95% CI [+0.005, +3.468]`) |
| `LR6-G3_context_selectivity_nostim` | `PASS` | `t_selectivity_aaab = +0.3961` (`20/20`, `p_sf = 1.91e-6`), `t_ab_vs_nostim = +0.4128` (`20/20`, `p_sf = 1.91e-6`), `NoStim yh_max = 0.0`, `e_sum = 0.0` |
| `LR6-G4_go_dissociation_noctx` | `PASS` | `rep_go_pfc = +3.177 Hz` (`16/20`, `p_sf = 4.58e-5`; `ctx_abl = +3.464 Hz`, `18/20`, `p_sf = 2.29e-5`); `nov_go_pfc = +5.321 Hz` (`18/20`, `p_sf = 3.81e-5`; `ctx_abl = +5.313 Hz`, `18/20`, `p_sf = 1.53e-5`) |
| `LR6-G5_dt005_robustness` | `PASS` | `30/30` completed (`[16391..16396]`), `0` aborts, `all_finite = true`, `max_rate = 15.32 Hz`, `dt005_t_selectivity = +0.4152`, `dt005_nostim_yh_max_ev = 0.0` |
| `LR6-G6_ephaptic_audit_and_viz` | `PASS` | `ephaptic_aaab = +1.068 Hz` (`p_sf = 0.0278`), `ephaptic_aaac = -0.165 Hz` (`p_sf = 0.925`); 4/4 `V0–V3` PNGs generated & inspected |

## 2. All Contrasts & Holm–Bonferroni (`m = 4`, Reported Verbatim)

- **Holm–Bonferroni (`m = 4`):**
  - `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 0.000153`
  - `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 0.000153`
  - `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 0.00299`
  - `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.293` *(positive `+0.443 Hz`, NS)*
- **Primary / secondary contrasts (`n = 20`, Wald 95% CI `mean ± 1.96·SE`, exact two-sided sign-flip `p_sf`):**
  - `expch_lo_v1_ch = +3.264 Hz` (`SD 3.258`, `SE 0.729`, `[+1.836, +4.692]`, `16/20`, `p_sf = 0.000504`)
  - `expch_lo_v1_ch_nostd = +1.528 Hz` (`SD 2.555`, `SE 0.571`, `[+0.408, +2.648]`, `7/20`, `p_sf = 0.0205`)
  - `expch_lo_sstd_ablation = +1.736 Hz` (`SD 3.951`, `SE 0.883`, `[+0.005, +3.468]`, `14/20`, `p_sf = 0.0716`)
  - `pure_ssa_v1_ch = +2.813 Hz` (`SD 3.300`, `SE 0.738`, `[+1.366, +4.259]`, `13/20`, `p_sf = 0.00150`)
  - `pure_ssa_v1_ch_nostd = +0.868 Hz` (`SD 2.076`, `SE 0.464`, `[-0.042, +1.778]`, `8/20`, `p_sf = 0.125`)
  - `pure_ssa_sstd_ablation = +1.944 Hz` (`SD 3.637`, `SE 0.813`, `[+0.350, +3.539]`, `13/20`, `p_sf = 0.0282`)
  - `expch_lo_v1_matched = +0.443 Hz` (`SD 1.804`, `SE 0.403`, `[-0.348, +1.233]`, `10/20`, `p_sf = 0.293`)
  - `t_selectivity_aaab = +0.3961` (`SD 0.1840`, `SE 0.0411`, `[+0.3155, +0.4768]`, `20/20`, `p_sf = 1.91e-6`)
  - `t_ab_vs_nostim = +0.4128` (`SD 0.1880`, `SE 0.0420`, `[+0.3304, +0.4952]`, `20/20`, `p_sf = 1.91e-6`)
  - `rep_go_pfc = +3.177 Hz` (`SD 2.411`, `SE 0.539`, `[+2.120, +4.234]`, `16/20`, `p_sf = 4.58e-5`)
  - `rep_go_pfc_noctx = -0.286 Hz` (`SD 0.492`, `SE 0.110`, `[-0.502, -0.071]`, `1/20`, `p_sf = 0.0273`)
  - `rep_go_ctx_ablation = +3.464 Hz` (`SD 2.564`, `SE 0.573`, `[+2.340, +4.587]`, `18/20`, `p_sf = 2.29e-5`)
  - `nov_go_pfc = +5.321 Hz` (`SD 4.266`, `SE 0.954`, `[+3.451, +7.191]`, `18/20`, `p_sf = 3.81e-5`)
  - `nov_go_pfc_noctx = +0.009 Hz` (`SD 0.931`, `SE 0.208`, `[-0.400, +0.417]`, `8/20`, `p_sf = 1.000`)
  - `nov_go_ctx_ablation = +5.313 Hz` (`SD 4.114`, `SE 0.920`, `[+3.510, +7.115]`, `18/20`, `p_sf = 1.53e-5`)
  - `nov_go_vs_dbac = +6.233 Hz` (`SD 4.521`, `SE 1.011`, `[+4.251, +8.214]`, `17/20`, `p_sf = 1.53e-5`)
  - `rep_go_pfc_s = +4.974 Hz` (`SD 3.642`, `SE 0.814`, `[+3.378, +6.570]`, `15/20`, `p_sf = 6.10e-5`)
  - `nov_go_pfc_s = +8.359 Hz` (`SD 6.624`, `SE 1.481`, `[+5.456, +11.262]`, `16/20`, `p_sf = 6.10e-5`)
  - `ephaptic_aaab = +1.068 Hz` (`SD 1.996`, `SE 0.446`, `[+0.193, +1.942]`, `14/20`, `p_sf = 0.0278`)
  - `ephaptic_aaac = -0.165 Hz` (`SD 7.398`, `SE 1.654`, `[-3.407, +3.077]`, `10/20`, `p_sf = 0.925`)
  - `aaab_pre_p4_yhat = 0.5164`, `aaab_max_p3_eneg = 0.2708`.

## 3. Three-Cohort Structural Synthesis (`990` Trials Across `v1`, `v3`, `v2`)

Across three disjoint 20-seed cohorts (`mg = 0.40`, `EGMParams()` frozen, `V1(M)` afferent):

| Version (seeds) | `kd_sens_pA` | Non-`NoSTD` ab | `NoSTD` ab | `dt=0.05` ab | `T_sel` | `Rep GO` (`p_sf`) | `Nov GO` (`p_sf`) | `sSTD abl` (`p_sf`) | `LO matched` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (`[16241..16260]`) | `55.0`* | `0/240` | `3/60` | `0/30` | `+0.517` | `+3.030` (`8.54e-4`) | `+6.267` (`1.53e-5`) | `NaN` | `-0.660` |
| `v3` (`[16391..16410]`) | `70.0` | `0/240` | `3/60` | `0/30` | `+0.396` | `+3.177` (`4.58e-5`) | `+5.321` (`3.81e-5`) | `+1.736` (`0.0716`) | `+0.443` |
| `v2` (`[16371..16390]`) | `95.0` | `0/240` | `0/60` | `0/30` | `+0.209` | `+0.538` (`0.0547`) | `+1.276` (`0.0117`) | `+1.319` (`0.264`) | `-0.547` |

*\*Default `LiteR1Params.kd_sens_pA = 55.0`; `v1`'s JSON receipt predates the `r1_kd_sens_pA` metadata key.*

**Two structural observations (both preserved without pooling or gate relaxation):**
1. Every single abort across all `990` trials (`6/6`: `v1` `3`, `v3` `3`) occurred **exclusively in `NoSTD` (`u_dep = 0.0`)**; all `720/720` non-`NoSTD` `dt = 0.1 ms` trials and all `90/90` `dt = 0.05 ms` trials had `0` aborts.
2. When `EGM` reads from `V1(M)` (which shares the foveal `kd_sens_pA` derivative input), a structural trade-off couples loop stability to context fidelity: `kd = 95` eliminates `NoSTD` aborts (`0/60`) but suppresses `T_sel` and `Rep GO`, whereas `kd = 55–70` preserves strong `GO` and `T_sel` (`20/20`) while leaving ~`5%` transient `NoSTD` overshoot aborts (and `sSTD` ablation `SD ≈ 4–5 Hz` remains marginal at `n = 20`). Decoupling `EGM`'s afferent from the motor-derivative input (e.g., `V1(S)` or `V4(M)`) is a principled architectural next step for `v4`.

## 4. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/large_r6_v3_v0_schematic.png`](figures/large_r6_v3_v0_schematic.png) — 7-area schematic (`mg=0.40, kd=70 pA`, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`) and block-diagonal kernel (`0 cross-area / 5474 pairs`).
- **V1:** [`figures/large_r6_v3_v1_spont_raster.png`](figures/large_r6_v3_v1_spont_raster.png) — 1.0 s spontaneous raster (`seed = 16391`, `max = 14.0 Hz`, `v_corr = 0.2778`).
- **V2:** [`figures/large_r6_v3_v2_closed_loop.png`](figures/large_r6_v3_v2_closed_loop.png) — Closed-loop `AAAC_nov_go` demo (`seed = 16391`, `0 aborts`, `sum(e_prev)` unclipped).
- **V3:** [`figures/large_r6_v3_v3_atlas.png`](figures/large_r6_v3_v3_atlas.png) — Multi-seed 3-panel atlas (`passed = False`, `seeds = 16391..16410`).

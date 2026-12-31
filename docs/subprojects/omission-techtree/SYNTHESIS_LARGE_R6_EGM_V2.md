# Synthesis: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v2`) — **`PARTIAL_NEGATIVE`**

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`4/6` gates PASS: `LR6-G1`, `LR6-G3`, `LR6-G5`, `LR6-G6` `True`; `LR6-G2` & `LR6-G4` `False`; preserved immutably with zero threshold relaxation)  
**Pre-exec freeze SHA:** `3f4661db` (parent `Large R6 v1` `PARTIAL_NEGATIVE` at `cb31d105`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Single delta vs `v1`:** `r1.kd_sens_pA: 55.0 → 95.0` (`motor_gain = 0.40`, `EGMParams()` 100% untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r6_fourglo_v2.json`](../../../works/fixation-oglo/data/techtree_large_r6_fourglo_v2.json) (`elapsed_s = 1249.80 s`)  
**Seeds:** `LARGE_R6_V2_DEV_SEEDS_20 = [16371..16390]` (`dt = 0.05 ms` on `[16371..16376]`; locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`LR6-G1..LR6-G6`, Exact Unchanged Thresholds)

| Gate | Status | Evidence |
|---|---|---|
| `LR6-G1_closure_determinism_firewall` | **`PASS`** | **`300/300` `dt = 0.1 ms` completed, `0` aborts across all 15 conditions**, `all_finite = true`, **`max_r50 = 0.8315`**, `max_rate = 14.68 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR6-G2_adaptation_lo_sstd` | **`FAIL`** | `expch_lo_v1_ch = +3.056 Hz` (`15/20`, `p_sf = 0.000580`) passed, **but** `expch_lo_sstd_ablation = +1.319 Hz` (`12/20`, `p_sf = 0.264 >= 0.05`) because `expch_lo_v1_ch_nostd = +1.736 Hz` (`p_sf = 0.0195`) |
| `LR6-G3_context_selectivity_nostim` | `PASS` | `t_selectivity_aaab = +0.2088` (`20/20`, `p_sf = 1.91e-6`), `t_ab_vs_nostim = +0.2382` (`20/20`, `p_sf = 1.91e-6`), `NoStim yh_max = 0.0`, `e_sum = 0.0` |
| `LR6-G4_go_dissociation_noctx` | **`FAIL`** | `rep_go_pfc = +0.538 Hz` (`7/20`, **`p_sf = 0.0547 >= 0.05`**); `rep_go_ctx_ablation = +0.521 Hz` (`9/20`, `p_sf = 0.0469`); `nov_go_pfc = +1.276 Hz` (`8/20`, `p_sf = 0.0117`); `nov_go_ctx_ablation = +1.102 Hz` (`9/20`, `p_sf = 0.0288`) |
| `LR6-G5_dt005_robustness` | `PASS` | `30/30` completed (`[16371..16376]`), `0` aborts, `all_finite = true`, `max_rate = 15.20 Hz`, `dt005_t_selectivity = +0.2296`, `dt005_nostim_yh_max_ev = 0.0` |
| `LR6-G6_ephaptic_audit_and_viz` | `PASS` | `ephaptic_aaab = +0.113 Hz` (`p_sf = 0.809`), `ephaptic_aaac = -1.432 Hz` (`p_sf = 0.198`); 4/4 `V0–V3` PNGs generated & inspected |

## 2. All Contrasts & Holm–Bonferroni (`m = 4`, Reported Verbatim)

- **Holm–Bonferroni (`m = 4`):**
  - `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 0.0469`
  - `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 0.0514`
  - `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 0.109`
  - `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.143`
- **Primary / secondary contrasts (`n = 20`, Wald 95% CI `mean ± 1.96·SE`, exact two-sided sign-flip `p_sf`):**
  - `expch_lo_v1_ch = +3.056 Hz` (`SD 3.221`, `SE 0.720`, `[+1.644, +4.467]`, `15/20`, `p_sf = 0.000580`)
  - `expch_lo_v1_ch_nostd = +1.736 Hz` (`SD 3.035`, `SE 0.679`, `[+0.406, +3.066]`, `11/20`, `p_sf = 0.0195`)
  - `expch_lo_sstd_ablation = +1.319 Hz` (`SD 5.127`, `SE 1.147`, `[-0.928, +3.567]`, `12/20`, `p_sf = 0.264`)
  - `pure_ssa_v1_ch = +2.049 Hz` (`SD 3.323`, `SE 0.743`, `[+0.592, +3.505]`, `13/20`, `p_sf = 0.0171`)
  - `pure_ssa_v1_ch_nostd = +0.938 Hz` (`SD 1.955`, `SE 0.437`, `[+0.081, +1.794]`, `8/20`, `p_sf = 0.0273`)
  - `pure_ssa_sstd_ablation = +1.111 Hz` (`SD 3.420`, `SE 0.765`, `[-0.388, +2.610]`, `11/20`, `p_sf = 0.180`)
  - `expch_lo_v1_matched = -0.547 Hz` (`SD 1.568`, `SE 0.351`, `[-1.234, +0.140]`, `8/20`, `p_sf = 0.143`)
  - `t_selectivity_aaab = +0.2088` (`SD 0.1129`, `SE 0.0252`, `[+0.1593, +0.2583]`, `20/20`, `p_sf = 1.91e-6`)
  - `t_ab_vs_nostim = +0.2382` (`SD 0.1230`, `SE 0.0275`, `[+0.1843, +0.2921]`, `20/20`, `p_sf = 1.91e-6`)
  - `rep_go_pfc = +0.538 Hz` (`SD 1.126`, `SE 0.252`, `[+0.045, +1.032]`, `7/20`, `p_sf = 0.0547`)
  - `rep_go_pfc_noctx = +0.017 Hz` (`SD 0.837`, `SE 0.187`, `[-0.350, +0.384]`, `4/20`, `p_sf = 1.000`)
  - `rep_go_ctx_ablation = +0.521 Hz` (`SD 1.086`, `SE 0.243`, `[+0.045, +0.997]`, `9/20`, `p_sf = 0.0469`)
  - `nov_go_pfc = +1.276 Hz` (`SD 2.106`, `SE 0.471`, `[+0.353, +2.199]`, `8/20`, `p_sf = 0.0117`)
  - `nov_go_pfc_noctx = +0.174 Hz` (`SD 1.152`, `SE 0.258`, `[-0.331, +0.678]`, `8/20`, `p_sf = 0.559`)
  - `nov_go_ctx_ablation = +1.102 Hz` (`SD 2.084`, `SE 0.466`, `[+0.189, +2.016]`, `9/20`, `p_sf = 0.0288`)
  - `nov_go_vs_dbac = +1.788 Hz` (`SD 2.900`, `SE 0.649`, `[+0.517, +3.059]`, `12/20`, `p_sf = 0.00760`)
  - `rep_go_pfc_s = +0.859 Hz` (`SD 1.742`, `SE 0.390`, `[+0.096, +1.623]`, `7/20`, `p_sf = 0.0469`)
  - `nov_go_pfc_s = +1.875 Hz` (`SD 3.317`, `SE 0.742`, `[+0.421, +3.329]`, `8/20`, `p_sf = 0.0195`)
  - `ephaptic_aaab = +0.113 Hz` (`SD 1.900`, `SE 0.425`, `[-0.720, +0.946]`, `8/20`, `p_sf = 0.809`)
  - `ephaptic_aaac = -1.432 Hz` (`SD 4.748`, `SE 1.062`, `[-3.513, +0.649]`, `4/20`, `p_sf = 0.198`)
  - `aaab_pre_p4_yhat = 0.1125`, `aaab_max_p3_eneg = 0.2246`.

## 3. Mechanistic Diagnosis: Stability vs `V1(M)` Motor-Derivative Contamination

Raising `r1.kd_sens_pA` from `55.0 → 95.0` **solved delayed-loop fixation stability completely** (`0/330` aborts, `max_r50 = 0.8315` vs `v1`'s `3/300` aborts, `max_r50 = 0.9998`). However, across these disjoint seed cohorts (`v1` `[16241..16260]` vs `v2` `[16371..16390]`), `aaab_max_p3_eneg` rose from `0.0 → 0.2246` (with `sum(e_prev)` peaking near `~1.8` in `V2`), `T_sel` dropped `2.48×` (`+0.5172 → +0.2088`), `aaab_pre_p4_yhat` dropped `5.00×` (`0.5626 → 0.1125`), and `Rep GO` fell from `+3.030 Hz (p = 0.000854)` to `+0.538 Hz (p = 0.0547)`. **Inferred mechanism** *(pending a matched-seed ablation screen)*: because `EGM` reads from `V1(M)` — the same pool receiving foveal derivative drive `kd_sens_pA * d_obs` — increasing `kd_sens_pA` amplifies motor-command derivative interference in `V1(M)`, producing spurious pre-probe `EGM` events. Concurrently, `sSTD` ablation variance was wide (`expch_lo_sstd_ablation = +1.319 Hz, SD 5.127, p_sf = 0.264`; `v1` had `NaN` due to `3` `NoSTD` aborts). This motivates screening the intermediate `kd = 70–75 pA` regime (and/or `V4` / `V1(S)` afferent separation) before `Large R6 v3`.

## 4. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/large_r6_v2_v0_schematic.png`](figures/large_r6_v2_v0_schematic.png) — 7-area schematic (`mg=0.40, kd=95 pA`, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`) and block-diagonal kernel (`0 cross-area / 5474 pairs`).
- **V1:** [`figures/large_r6_v2_v1_spont_raster.png`](figures/large_r6_v2_v1_spont_raster.png) — 1.0 s spontaneous raster (`seed = 16371`, `max = 14.0 Hz`, `v_corr = 0.2783`).
- **V2:** [`figures/large_r6_v2_v2_closed_loop.png`](figures/large_r6_v2_v2_closed_loop.png) — Closed-loop `AAAC_nov_go` demo (`seed = 16371`, `0 aborts`); clearly reveals the `sum(e_prev) ≈ 1.8` motor-derivative spike contamination around `t ≈ 16.0 s`.
- **V3:** [`figures/large_r6_v2_v3_atlas.png`](figures/large_r6_v2_v3_atlas.png) — Multi-seed 3-panel atlas (`passed = False`, `seeds = 16371..16390`).

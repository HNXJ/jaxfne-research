# Synthesis: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v1`) — **`PARTIAL_NEGATIVE`**

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`4/6` gates PASS: `LR6-G3`, `LR6-G4`, `LR6-G5`, `LR6-G6` `True`; `LR6-G1` & `LR6-G2` `False`; preserved immutably with zero threshold relaxation)  
**Pre-exec freeze SHA:** `1cfddb00` (parent baseline `Large R5 v1` `QUALIFIED` at `5c2de641`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r6_fourglo_v1.json`](../../../works/fixation-oglo/data/techtree_large_r6_fourglo_v1.json) (`elapsed_s = 1241.24 s`)  
**Seeds:** `LARGE_R6_DEV_SEEDS_20 = [16241..16260]` (`dt = 0.05 ms` on `[16241..16246]`; locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`LR6-G1..LR6-G6`, Exact Frozen `Lite R6 v4 / Mid R6` Thresholds)

| Gate | Status | Evidence |
|---|---|---|
| `LR6-G1_closure_determinism_firewall` | **`FAIL`** | `297/300` `dt = 0.1 ms` completed (`3` aborts, **all in `NoSTD` arms**: `NoSTD_AAAA_rep_go` `[16246]`, `NoSTD_AAAB_std` `[16246]`, `NoSTD_DCBA_ms` `[16260]`; `0/240` aborts across all 12 non-`NoSTD` conditions); `all_finite = true`, `max_r50 = 0.9998`, `max_rate = 15.38 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR6-G2_adaptation_lo_sstd` | **`FAIL`** | `expch_lo_v1_ch = +3.438 Hz` (`17/20`, `p_sf = 5.34e-5`) passed, **but** `expch_lo_v1_ch_nostd` and `expch_lo_sstd_ablation` returned `null` (`NaN`) due to incomplete `NoSTD` seed `16246` |
| `LR6-G3_context_selectivity_nostim` | `PASS` | `t_selectivity_aaab = +0.5172` (`20/20`, `p_sf = 1.91e-6`), `t_ab_vs_nostim = +0.5299` (`20/20`, `p_sf = 1.91e-6`), `NoStim yh_max = 0.0`, `e_sum = 0.0` |
| `LR6-G4_go_dissociation_noctx` | `PASS` | `rep_go_pfc = +3.030 Hz` (`12/20`, `p_sf = 0.000854`; `ctx_abl = +3.247 Hz`, `15/20`, `p_sf = 0.000397`); `nov_go_pfc = +6.267 Hz` (`17/20`, `p_sf = 1.53e-5`; `ctx_abl = +5.417 Hz`, `13/20`, `p_sf = 0.000458`) |
| `LR6-G5_dt005_robustness` | `PASS` | `30/30` completed (`[16241..16246]`), `0` aborts, `all_finite = true`, `max_rate = 14.56 Hz`, `dt005_t_selectivity = +0.4885`, `dt005_nostim_yh_max_ev = 0.0` |
| `LR6-G6_ephaptic_audit_and_viz` | `PASS` | `ephaptic_aaab = -0.313 Hz` (`p_sf = 0.515`), `ephaptic_aaac = -3.967 Hz` (`p_sf = 0.0194`); 4/4 `V0–V3` PNGs generated & inspected |

## 2. All Contrasts & Holm–Bonferroni (`m = 4`, Reported Verbatim)

- **Holm–Bonferroni (`m = 4`):**
  - `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 6.10e-5`
  - `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 0.00256`
  - `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 0.0104`
  - `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.0284` *(negative sign — see below)*
- **Primary / secondary contrasts (`n = 20`, Wald 95% CI `mean ± 1.96·SE`, exact two-sided sign-flip `p_sf`):**
  - `expch_lo_v1_ch = +3.438 Hz` (`SD 2.764`, `SE 0.618`, `[+2.226, +4.649]`, `17/20`, `p_sf = 5.34e-5`)
  - `expch_lo_v1_ch_nostd = NaN` (`8` positive of `19` finite pairs; aborted on `16246`)
  - `expch_lo_sstd_ablation = NaN` (`10` positive of `19` finite pairs; aborted on `16246`)
  - `pure_ssa_v1_ch = +2.639 Hz` (`SD 3.458`, `SE 0.773`, `[+1.123, +4.155]`, `16/20`, `p_sf = 0.00518`)
  - `pure_ssa_v1_ch_nostd = NaN` (`8` positive of `18` finite pairs; aborted on `16246`/`16260`)
  - `pure_ssa_sstd_ablation = NaN` (`14` positive of `18` finite pairs; aborted on `16246`/`16260`)
  - `expch_lo_v1_matched = V1(AAAB_std − DCAB_ms) = -0.660 Hz` (`SD 1.210`, `SE 0.271`, `[-1.190, -0.129]`, `4/20`, `p_sf = 0.0284`) — **preserved negative secondary diagnostic** (consistent with `Mid R6`'s `-0.790 Hz`)
  - `t_selectivity_aaab = +0.5172` (`SD 0.1357`, `SE 0.0303`, `[+0.4577, +0.5767]`, `20/20`, `p_sf = 1.91e-6`)
  - `t_ab_vs_nostim = +0.5299` (`SD 0.1407`, `SE 0.0315`, `[+0.4683, +0.5916]`, `20/20`, `p_sf = 1.91e-6`)
  - `rep_go_pfc = +3.030 Hz` (`SD 3.134`, `SE 0.701`, `[+1.656, +4.403]`, `12/20`, `p_sf = 0.000854`)
  - `rep_go_pfc_noctx = -0.217 Hz` (`SD 0.639`, `SE 0.143`, `[-0.497, +0.063]`, `1/20`, `p_sf = 0.141`)
  - `rep_go_ctx_ablation = +3.247 Hz` (`SD 3.149`, `SE 0.704`, `[+1.866, +4.627]`, `15/20`, `p_sf = 0.000397`)
  - `nov_go_pfc = +6.267 Hz` (`SD 5.073`, `SE 1.134`, `[+4.044, +8.491]`, `17/20`, `p_sf = 1.53e-5`)
  - `nov_go_pfc_noctx = +0.851 Hz` (`SD 0.772`, `SE 0.173`, `[+0.512, +1.189]`, `13/20`, `p_sf = 0.000366`)
  - `nov_go_ctx_ablation = +5.417 Hz` (`SD 5.153`, `SE 1.152`, `[+3.158, +7.675]`, `13/20`, `p_sf = 0.000458`)
  - `nov_go_vs_dbac = +5.590 Hz` (`SD 5.447`, `SE 1.218`, `[+3.203, +7.978]`, `14/20`, `p_sf = 0.000526`)
  - `rep_go_pfc_s = +4.609 Hz` (`SD 4.560`, `SE 1.020`, `[+2.611, +6.608]`, `12/20`, `p_sf = 0.000854`)
  - `nov_go_pfc_s = +9.453 Hz` (`SD 7.770`, `SE 1.737`, `[+6.048, +12.858]`, `17/20`, `p_sf = 1.53e-5`)
  - `ephaptic_aaab = -0.313 Hz` (`SD 2.065`, `SE 0.462`, `[-1.218, +0.593]`, `6/20`, `p_sf = 0.515`)
  - `ephaptic_aaac = -3.967 Hz` (`SD 6.823`, `SE 1.526`, `[-6.957, -0.977]`, `7/20`, `p_sf = 0.0194`) — **preserved negative ephaptic contrast**
  - `aaab_pre_p4_yhat = 0.5626`, `aaab_max_p3_eneg = 0.0`.

## 3. Failure Localization & Mechanistic Finding

All `3/3` aborts occurred **exclusively** inside the `NoSTD` ablation (`u_dep = 0.0`, static `x_static_nostd = 0.65`, giving `w_static = 0.825`), while every non-`NoSTD` main trial (`240/240`) and every `dt = 0.05 ms` trial (`30/30`) completed with `0` aborts. Crucially, the observed active-epoch `x_syn_mean_active` in `Full` is **`0.8470`** (`AAAB_std`), **`0.8478`** (`AAAA_rep_go`, `w_scale ≈ 0.924`), and **`0.7579`** (`DCBA_ms`, `w_scale ≈ 0.879`) — all substantially higher than the inherited `x_static_nostd = 0.65` (`w_static = 0.825`). Thus `v1`'s `NoSTD` arm was **not conductance-matched** to `Full` in the 7-area `Large` network, simultaneously removing `sSTD` adaptation and attenuating recurrent gain enough to cause rare late fixation aborts on `seeds 16246` and `16260`. This motivates a conductance-matched `NoSTD` intervention (`v2`, fresh disjoint seeds, zero gate relaxation) while preserving `v1` immutably. *(Note: `all_finite_01 = true` checks per-step state finiteness during simulation, not post-abort `NaN` summaries.)*

## 4. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/large_r6_v0_schematic.png`](figures/large_r6_v0_schematic.png) — 7-area `S/M/D` schematic (`mg=0.40`, `V1(M)` afferent, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`) and block-diagonal ephaptic kernel (`0 cross-area / 5474 pairs`).
- **V1:** [`figures/large_r6_v1_spont_raster.png`](figures/large_r6_v1_spont_raster.png) — 1.0 s spontaneous 7-area raster (`seed = 16241`, `max = 13.0 Hz`, `v_corr = 0.2932`).
- **V2:** [`figures/large_r6_v2_closed_loop.png`](figures/large_r6_v2_closed_loop.png) — Closed-loop `AAAC_nov_go` demo trial (`seed = 16241`, `0 aborts`, `sum(e_prev)` unclipped).
- **V3:** [`figures/large_r6_v3_atlas.png`](figures/large_r6_v3_atlas.png) — Multi-seed 3-panel atlas (`passed = False`, `seeds = 16241..16260`).

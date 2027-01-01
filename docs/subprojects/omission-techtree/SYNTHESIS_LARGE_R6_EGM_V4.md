# Synthesis: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v4`) — **`PARTIAL_NEGATIVE`**

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`5/6` gates PASS: `LR6-G1`, `LR6-G3`, `LR6-G4`, `LR6-G5`, `LR6-G6` `True`; `LR6-G2` `False`; preserved immutably with zero threshold relaxation)  
**Pre-exec freeze SHA:** `4c1749e1` (parent `Large R6 v3` `PARTIAL_NEGATIVE` at `64b64157`; `v2` at `aa012727`; `v1` at `cb31d105`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Single delta vs `v3`:** `r1.motor_gain: 0.40 → 0.32` (`r1.kd_sens_pA = 70.0`, `kp_sens_pA = 180.0`, `d_obs_clip = 8.0`, `tau_readout_s = 0.04`, all `30` `EGMParams()` fields untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r6_fourglo_v4.json`](../../../works/fixation-oglo/data/techtree_large_r6_fourglo_v4.json) (`elapsed_s = 1265.83 s`, zero `NaN` tokens)  
**Seeds:** `LARGE_R6_V4_DEV_SEEDS_20 = [16411..16430]` (`dt = 0.05 ms` on `[16411..16416]`; locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`LR6-G1..LR6-G6`, Exact Unchanged Thresholds)

| Gate | Status | Evidence |
|---|---|---|
| `LR6-G1_closure_determinism_firewall` | `PASS` | `300/300` `dt = 0.1 ms` completed (`incomplete_by_cond = {}`), **`0` aborts across all `15` conditions** (`0/60` `NoSTD`, `0/240` non-`NoSTD`), `all_finite_01 = true`, `max_r50 = 0.9262`, `max_rate = 15.56 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR6-G2_adaptation_lo_sstd` | **`FAIL`** | `expch_lo_v1_ch = +3.056 Hz` (`16/20`, `p_sf = 0.000748`) passed, **but** `expch_lo_sstd_ablation = +1.736 Hz` (`10/20`, `SD = 5.180 Hz`, **`p_sf = 0.159 >= 0.05`**; `Wald 95% CI [-0.534, +4.006]`) |
| `LR6-G3_context_selectivity_nostim` | `PASS` | `t_selectivity_aaab = +0.5184` (`20/20`, `p_sf = 1.91e-6`), `t_ab_vs_nostim = +0.5303` (`20/20`, `p_sf = 1.91e-6`), `NoStim yh_max = 0.0`, `e_sum = 0.0` |
| `LR6-G4_go_dissociation_noctx` | `PASS` | `rep_go_pfc = +4.253 Hz` (`18/20`, `p_sf = 7.63e-6`; `ctx_abl = +4.505 Hz`, `19/20`, `p_sf = 3.81e-6`); `nov_go_pfc = +8.247 Hz` (`19/20`, `p_sf = 3.81e-6`; `ctx_abl = +7.691 Hz`, `19/20`, `p_sf = 7.63e-6`) |
| `LR6-G5_dt005_robustness` | `PASS` | `30/30` completed (`[16411..16416]`), `0` aborts, `all_finite = true`, `max_rate = 16.20 Hz`, `dt005_t_selectivity = +0.5366`, `dt005_nostim_yh_max_ev = 0.0` |
| `LR6-G6_ephaptic_audit_and_viz` | `PASS` | `ephaptic_aaab = +0.017 Hz` (`p_sf = 0.983`), `ephaptic_aaac = -0.156 Hz` (`p_sf = 0.913`); 4/4 `V0–V3` PNGs generated (`90–440 KB`) |

## 2. All Contrasts & Holm–Bonferroni (`m = 4`, Reported Verbatim)

- **Holm–Bonferroni (`m = 4`):**
  - `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 1.53e-5`
  - `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 2.29e-5`
  - `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 3.05e-4`
  - `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.431` *(`-0.278 Hz`, NS)*
- **Primary / secondary contrasts (`n = 20`, Wald 95% CI `mean ± 1.96·SE`, exact two-sided sign-flip `p_sf`):**
  - `expch_lo_v1_ch = +3.056 Hz` (`SD 3.253`, `SE 0.727`, `[+1.630, +4.481]`, `16/20`, `p_sf = 0.000748`)
  - `expch_lo_v1_ch_nostd = +1.319 Hz` (`SD 3.533`, `SE 0.790`, `[-0.229, +2.868]`, `11/20`, `p_sf = 0.110`)
  - `expch_lo_sstd_ablation = +1.736 Hz` (`SD 5.180`, `SE 1.158`, `[-0.534, +4.006]`, `10/20`, `p_sf = 0.159`)
  - `pure_ssa_v1_ch = +2.812 Hz` (`SD 2.699`, `SE 0.603`, `[+1.630, +3.995]`, `15/20`, `p_sf = 0.000153`)
  - `pure_ssa_v1_ch_nostd = +0.451 Hz` (`SD 2.290`, `SE 0.512`, `[-0.552, +1.455]`, `7/20`, `p_sf = 0.309`)
  - `pure_ssa_sstd_ablation = +2.361 Hz` (`SD 3.924`, `SE 0.878`, `[+0.641, +4.081]`, `12/20`, `p_sf = 0.0135`)
  - `expch_lo_v1_matched = -0.278 Hz` (`SD 1.475`, `SE 0.330`, `[-0.924, +0.369]`, `6/20`, `p_sf = 0.431`)
  - `t_selectivity_aaab = +0.5184` (`SD 0.1690`, `SE 0.0378`, `[+0.4443, +0.5924]`, `20/20`, `p_sf = 1.91e-6`)
  - `t_ab_vs_nostim = +0.5303` (`SD 0.1680`, `SE 0.0376`, `[+0.4567, +0.6039]`, `20/20`, `p_sf = 1.91e-6`)
  - `rep_go_pfc = +4.253 Hz` (`SD 2.053`, `SE 0.459`, `[+3.354, +5.153]`, `18/20`, `p_sf = 7.63e-6`)
  - `rep_go_pfc_noctx = -0.252 Hz` (`SD 0.750`, `SE 0.168`, `[-0.581, +0.077]`, `3/20`, `p_sf = 0.184`)
  - `rep_go_ctx_ablation = +4.505 Hz` (`SD 2.270`, `SE 0.507`, `[+3.511, +5.500]`, `19/20`, `p_sf = 3.81e-6`)
  - `nov_go_pfc = +8.247 Hz` (`SD 4.013`, `SE 0.897`, `[+6.488, +10.005]`, `19/20`, `p_sf = 3.81e-6`)
  - `nov_go_pfc_noctx = +0.556 Hz` (`SD 0.855`, `SE 0.191`, `[+0.181, +0.930]`, `12/20`, `p_sf = 0.0117`)
  - `nov_go_ctx_ablation = +7.691 Hz` (`SD 4.232`, `SE 0.946`, `[+5.836, +9.546]`, `19/20`, `p_sf = 7.63e-6`)
  - `nov_go_vs_dbac = +8.047 Hz` (`SD 4.064`, `SE 0.909`, `[+6.266, +9.828]`, `18/20`, `p_sf = 1.14e-5`)
  - `rep_go_pfc_s = +6.589 Hz` (`SD 3.066`, `SE 0.686`, `[+5.245, +7.932]`, `18/20`, `p_sf = 7.63e-6`)
  - `nov_go_pfc_s = +12.526 Hz` (`SD 6.344`, `SE 1.419`, `[+9.746, +15.306]`, `18/20`, `p_sf = 7.63e-6`)
  - `ephaptic_aaab = +0.017 Hz` (`SD 1.679`, `SE 0.376`, `[-0.719, +0.753]`, `7/20`, `p_sf = 0.983`)
  - `ephaptic_aaac = -0.156 Hz` (`SD 5.955`, `SE 1.332`, `[-2.766, +2.453]`, `8/20`, `p_sf = 0.913`)
  - `aaab_pre_p4_yhat = 0.7697`, `aaab_max_p3_eneg = 0.1500`.

## 3. Four-Cohort Trajectory Synthesis (`1317/1320` Completed Trials Across `v1–v4`)

Across four disjoint 20-seed cohorts (`EGMParams()` frozen, `V1(M)` afferent, zero gate relaxation):

| Version (seeds) | `mg` / `kd` | Gates | Aborts (`dt=0.1` / `0.05`) | `T_sel` | `Rep GO` (`p_sf`) | `Nov GO` (`p_sf`) | `LO` (`p_sf`) | `LO_nostd` | `sSTD abl` (`p_sf`) | `SSA sSTD abl` (`p_sf`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (`[16241..16260]`) | `0.40 / 55.0`* | `4/6` | `3/300` / `0/30` | `+0.517` | `+3.030` (`8.54e-4`) | `+6.267` (`1.53e-5`) | `+3.438` (`5.34e-5`) | `NaN` | `NaN` | `NaN` |
| `v2` (`[16371..16390]`) | `0.40 / 95.0` | `4/6` | `0/300` / `0/30` | `+0.209` | `+0.538` (`0.0547`) | `+1.276` (`0.0117`) | `+3.056` (`5.80e-4`) | `+1.736` | `+1.319` (`0.264`) | `+1.111` (`0.180`) |
| `v3` (`[16391..16410]`) | `0.40 / 70.0` | `4/6` | `3/300` / `0/30` | `+0.396` | `+3.177` (`4.58e-5`) | `+5.321` (`3.81e-5`) | `+3.264` (`5.04e-4`) | `+1.528` | `+1.736` (`0.0716`) | `+1.944` (`0.0282`) |
| **`v4` (`[16411..16430]`)** | **`0.32 / 70.0`** | **`5/6`** | **`0/300` / `0/30`** | **`+0.518`** | **`+4.253` (`7.63e-6`)** | **`+8.247` (`3.81e-6`)** | `+3.056` (`7.48e-4`) | **`+1.319`** | `+1.736` (`0.159`) | **`+2.361` (`0.0135`)** |

*\*Default `LiteR1Params.kd_sens_pA = 55.0`; `v1` predates the `r1_kd_sens_pA` receipt key.*

**Scientific findings from `v4`:**
1. **Closed-loop stabilization resolved cleanly without sacrificing `GO`:** lowering `motor_gain` from `0.40 → 0.32` at `kd_sens_pA = 70.0` eliminated all `NoSTD` aborts (`0/330` total, `max_r50 = 0.9262`) while achieving the **strongest `T_sel` (`+0.5184`), `aaab_pre_p4_yhat` (`0.7697`), `Rep GO` (`+4.253 Hz`, `18/20`), and `Nov GO` (`+8.247 Hz`, `19/20`)** of the entire `Large R6` series.
2. **Consistent `sSTD`-ablation diagnostic across `v2–v4` (non-pooled observation):** across three independent `0`-abort / completed 20-seed cohorts (`v2`, `v3`, `v4`), `expch_lo_sstd_ablation` sits consistently positive at `+1.32` to `+1.74 Hz` with wide seed variance (`SD = 3.95–5.18 Hz`), while `expch_lo_v1_ch_nostd` retains a positive `+1.32` to `+1.74 Hz` residual (consistent with motor-recoil / `NoSTD` closed-loop confounding on the `AB − AA` contrast, because pure `DCBA − AAAA` SSA yields `pure_ssa_v1_ch_nostd = +0.451 Hz, p_sf = 0.309` and `pure_ssa_sstd_ablation = +2.361 Hz, p_sf = 0.0135` on the same `v4` cohort).
3. **Preserved nulls:** `expch_lo_v1_matched = -0.278 Hz` (`p_sf = 0.431`), `ephaptic_aaab = +0.017 Hz` (`p_sf = 0.983`), and `ephaptic_aaac = -0.156 Hz` (`p_sf = 0.913`); `nov_go_pfc_noctx = +0.556 Hz` (`p_sf = 0.0117`, small residual vs `+7.691 Hz` context ablation).
4. **Why `LR6-G2` stays `FAIL`:** zero threshold relaxation or retrospective pooling. Qualifying `Large R6` cleanly on `LR6-G2` requires either larger pre-registered sample size (e.g., `n = 40–60` given `effect ≈ +1.6 Hz, SD ≈ 4.5 Hz`) or reducing closed-loop variance in `NoSTD` `AAAB − AAAA`.

## 4. Visualizations (`V0–V3`, all generated)

- **V0:** [`figures/large_r6_v4_v0_schematic.png`](figures/large_r6_v4_v0_schematic.png) — 7-area schematic (`mg=0.32, kd=70 pA`, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`, `210 KB`).
- **V1:** [`figures/large_r6_v4_v1_spont_raster.png`](figures/large_r6_v4_v1_spont_raster.png) — 1.0 s spontaneous raster (`seed = 16411`, `170 KB`).
- **V2:** [`figures/large_r6_v4_v2_closed_loop.png`](figures/large_r6_v4_v2_closed_loop.png) — Closed-loop `AAAC_nov_go` demo (`seed = 16411`, `440 KB`).
- **V3:** [`figures/large_r6_v4_v3_atlas.png`](figures/large_r6_v4_v3_atlas.png) — Multi-seed 3-panel atlas (`passed = False`, `seeds = 16411..16430`, `90 KB`).

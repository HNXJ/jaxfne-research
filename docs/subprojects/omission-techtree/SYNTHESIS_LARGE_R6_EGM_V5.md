# Synthesis: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v5`) — **`QUALIFIED`**

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (**`6/6` gates PASS**: `LR6-G1..LR6-G6` all `True`, `passed = true`; zero threshold relaxation; `v1–v4` `PARTIAL_NEGATIVE` receipts preserved immutably)  
**Pre-exec freeze SHA:** `1497993b` (parent `Large R6 v4` `PARTIAL_NEGATIVE` at `fce0ee02`; `v3` at `64b64157`; `v2` at `aa012727`; `v1` at `cb31d105`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Single delta vs `v4`:** pre-registered sample size **`n: 20 → 40`** (zero parameter/circuit changes: `motor_gain = 0.32`, `kd_sens_pA = 70.0`, `kp_sens_pA = 180.0`, `d_obs_clip = 8.0`, `tau_readout_s = 0.04`, all `30` `EGMParams()` fields untouched; deterministic Phipson–Smyth MC sign-flip `B = 100,000, seed = 20261231` for `n > 20`)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r6_fourglo_v5.json`](../../../works/fixation-oglo/data/techtree_large_r6_fourglo_v5.json) (`elapsed_s = 2401.91 s`, zero `NaN`/`Infinity` tokens)  
**Seeds:** `LARGE_R6_V5_DEV_SEEDS_40 = [16431..16470]` (`dt = 0.05 ms` on `[16431..16436]`; locked confirmatory `[16127..16134]` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`LR6-G1..LR6-G6`, Exact Unchanged Thresholds)

| Gate | Status | Evidence (`n = 40`, `[16431..16470]`) |
|---|---|---|
| `LR6-G1_closure_determinism_firewall` | **`PASS`** | **`600/600` `dt = 0.1 ms` completed** (`incomplete_by_cond = {}`), **`0` aborts across all `15` conditions**, `all_finite_01 = true`, `max_r50 = 0.8929`, `max_rate = 16.20 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR6-G2_adaptation_lo_sstd` | **`PASS`** | `expch_lo_v1_ch = +3.854 Hz` (`38/40`, `p_sf = 1.00e-5`); `expch_lo_sstd_ablation = +2.413 Hz` (`28/40`, `SD = 3.862`, `Wald 95% CI [+1.216, +3.610]`, **`p_sf = 4.50e-4`**) |
| `LR6-G3_context_selectivity_nostim` | **`PASS`** | `t_selectivity_aaab = +0.5274` (`40/40`, `p_sf = 1.00e-5`), `t_ab_vs_nostim = +0.5383` (`40/40`, `p_sf = 1.00e-5`), `NoStim yh_max = 0.0`, `e_sum = 0.0` |
| `LR6-G4_go_dissociation_noctx` | **`PASS`** | `rep_go_pfc = +3.416 Hz` (`31/40`, `p_sf = 1.00e-5`; `ctx_abl = +3.520 Hz`, `32/40`, `p_sf = 1.00e-5`); `nov_go_pfc = +6.931 Hz` (`35/40`, `p_sf = 1.00e-5`; `ctx_abl = +6.437 Hz`, `34/40`, `p_sf = 1.00e-5`) |
| `LR6-G5_dt005_robustness` | **`PASS`** | `30/30` completed (`[16431..16436]`), `0` aborts, `all_finite = true`, `max_rate = 15.56 Hz`, `dt005_t_selectivity = +0.5006`, `dt005_nostim_yh_max_ev = 0.0` |
| `LR6-G6_ephaptic_audit_and_viz` | **`PASS`** | `ephaptic_aaab = +0.521 Hz` (`p_sf = 0.134`), `ephaptic_aaac = -1.845 Hz` (`p_sf = 0.0725`); 4/4 `V0–V3` PNGs generated (`88–433 KB`) |

## 2. All Contrasts & Holm–Bonferroni (`m = 4`, Reported Verbatim)

Inference for `n = 40`: deterministic Phipson–Smyth MC two-sided sign-flip test (`p_sf_method = "mc_sign_flip_100000_seed20261231"`, floor `1 / 100,001 = 9.9999e-6`, displayed `1.00e-5`). Display `ci95` uses Wald `mean ± 1.96 · SE` (`t_{39,0.975} = 2.023`; gates depend only on `p_sf_two_sided < 0.05`).

- **Holm–Bonferroni (`m = 4`):**
  - `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 4.00e-5`
  - `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 4.00e-5`
  - `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 1.20e-4`
  - `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.0459` *(negative `-0.417 Hz`, preserved below)*
- **Primary / secondary contrasts (`n = 40`):**
  - `expch_lo_v1_ch = +3.854 Hz` (`SD 2.852`, `SE 0.451`, `[+2.970, +4.738]`, `38/40`, `p_sf = 1.00e-5`)
  - `expch_lo_v1_ch_nostd = +1.441 Hz` (`SD 3.027`, `SE 0.479`, `[+0.503, +2.379]`, `21/40`, `p_sf = 0.00509`)
  - `expch_lo_sstd_ablation = +2.413 Hz` (`SD 3.862`, `SE 0.611`, `[+1.216, +3.610]`, `28/40`, `p_sf = 4.50e-4`)
  - `pure_ssa_v1_ch = +2.535 Hz` (`SD 3.286`, `SE 0.520`, `[+1.516, +3.553]`, `34/40`, `p_sf = 6.00e-5`)
  - `pure_ssa_v1_ch_nostd = +1.476 Hz` (`SD 2.951`, `SE 0.467`, `[+0.561, +2.390]`, `19/40`, `p_sf = 0.00343`)
  - `pure_ssa_sstd_ablation = +1.059 Hz` (`SD 4.249`, `SE 0.672`, `[-0.258, +2.376]`, `25/40`, `p_sf = 0.129`)
  - `expch_lo_v1_matched = -0.417 Hz` (`SD 1.265`, `SE 0.200`, `[-0.809, -0.025]`, `15/40`, `p_sf = 0.0459`)
  - `t_selectivity_aaab = +0.5274` (`SD 0.1554`, `SE 0.0246`, `[+0.4792, +0.5756]`, `40/40`, `p_sf = 1.00e-5`)
  - `t_ab_vs_nostim = +0.5383` (`SD 0.1528`, `SE 0.0242`, `[+0.4910, +0.5857]`, `40/40`, `p_sf = 1.00e-5`)
  - `rep_go_pfc = +3.416 Hz` (`SD 2.630`, `SE 0.416`, `[+2.601, +4.231]`, `31/40`, `p_sf = 1.00e-5`)
  - `rep_go_pfc_noctx = -0.104 Hz` (`SD 0.696`, `SE 0.110`, `[-0.320, +0.112]`, `7/40`, `p_sf = 0.396`)
  - `rep_go_ctx_ablation = +3.520 Hz` (`SD 2.571`, `SE 0.407`, `[+2.723, +4.317]`, `32/40`, `p_sf = 1.00e-5`)
  - `nov_go_pfc = +6.931 Hz` (`SD 4.248`, `SE 0.672`, `[+5.615, +8.248]`, `35/40`, `p_sf = 1.00e-5`)
  - `nov_go_pfc_noctx = +0.495 Hz` (`SD 0.875`, `SE 0.138`, `[+0.224, +0.766]`, `22/40`, `p_sf = 0.00128`)
  - `nov_go_ctx_ablation = +6.437 Hz` (`SD 4.309`, `SE 0.681`, `[+5.101, +7.772]`, `34/40`, `p_sf = 1.00e-5`)
  - `nov_go_vs_dbac = +7.214 Hz` (`SD 4.574`, `SE 0.723`, `[+5.796, +8.631]`, `34/40`, `p_sf = 1.00e-5`)
  - `rep_go_pfc_s = +5.365 Hz` (`SD 4.112`, `SE 0.650`, `[+4.090, +6.639]`, `30/40`, `p_sf = 1.00e-5`)
  - `nov_go_pfc_s = +10.755 Hz` (`SD 6.705`, `SE 1.060`, `[+8.677, +12.833]`, `32/40`, `p_sf = 1.00e-5`)
  - `ephaptic_aaab = +0.521 Hz` (`SD 2.133`, `SE 0.337`, `[-0.140, +1.182]`, `22/40`, `p_sf = 0.134`)
  - `ephaptic_aaac = -1.845 Hz` (`SD 6.304`, `SE 0.997`, `[-3.798, +0.109]`, `14/40`, `p_sf = 0.0725`)
  - `aaab_pre_p4_yhat = 0.6412`, `aaab_max_p3_eneg = 0.0500`.

## 3. Five-Cohort Trajectory (`1947/1950` Completed Trials Across `v1–v5`)

| Version (seeds, `n`) | `mg` / `kd` | Gates | Aborts (`dt=0.1` / `0.05`) | `T_sel` | `Rep GO` (`p_sf`) | `Nov GO` (`p_sf`) | `LO` (`p_sf`) | `LO_nostd` | `sSTD abl` (`p_sf`) | `SSA sSTD abl` (`p_sf`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (`[16241..16260]`, `20`) | `0.40 / 55.0`* | `4/6` | `3/300` / `0/30` | `+0.517` | `+3.030` (`8.54e-4`) | `+6.267` (`1.53e-5`) | `+3.438` (`5.34e-5`) | `NaN` | `NaN` | `NaN` |
| `v2` (`[16371..16390]`, `20`) | `0.40 / 95.0` | `4/6` | `0/300` / `0/30` | `+0.209` | `+0.538` (`0.0547`) | `+1.276` (`0.0117`) | `+3.056` (`5.80e-4`) | `+1.736` | `+1.319` (`0.264`) | `+1.111` (`0.180`) |
| `v3` (`[16391..16410]`, `20`) | `0.40 / 70.0` | `4/6` | `3/300` / `0/30` | `+0.396` | `+3.177` (`4.58e-5`) | `+5.321` (`3.81e-5`) | `+3.264` (`5.04e-4`) | `+1.528` | `+1.736` (`0.0716`) | `+1.944` (`0.0282`) |
| `v4` (`[16411..16430]`, `20`) | `0.32 / 70.0` | `5/6` | `0/300` / `0/30` | `+0.518` | `+4.253` (`7.63e-6`) | `+8.247` (`3.81e-6`) | `+3.056` (`7.48e-4`) | `+1.319` | `+1.736` (`0.159`) | `+2.361` (`0.0135`) |
| **`v5` (`[16431..16470]`, `40`)** | **`0.32 / 70.0`** | **`6/6`** | **`0/600` / `0/30`** | **`+0.527`** | **`+3.416` (`1.00e-5`)** | **`+6.931` (`1.00e-5`)** | **`+3.854` (`1.00e-5`)** | `+1.441` | **`+2.413` (`4.50e-4`)** | `+1.059` (`0.129`) |

*\*Default `LiteR1Params.kd_sens_pA = 55.0`; `v1` predates the `r1_kd_sens_pA` receipt key. `v1` completed `297/300` `dt = 0.1 ms` trials (`3` incomplete `NoSTD` aborts), whereas `v3` completed `300/300` (`3` transient `NoSTD` aborts that re-acquired), giving `1947/1950` completed across `v1–v5`.*

**Key scientific conclusions & preserved negatives/limitations:**
- **Zero-abort stability confirmed at scale:** `0/960` aborts across `v4` + `v5` (`[16411..16470]`, `900` main + `60` `dt = 0.05 ms` trials) at `mg = 0.32, kd = 70.0`, with frozen `EGMParams()` and `max_r50 = 0.8929`.
- **Clean local–global dissociation:** `expch_lo_v1_ch` (`+3.854 Hz`, `38/40`) and `expch_lo_sstd_ablation` (`+2.413 Hz`, `28/40`, `p_sf = 4.50e-4`) coexist with strong `NoCtx`-ablated global oddballs (`rep_go_ctx_ablation = +3.520 Hz`, `32/40`; `nov_go_ctx_ablation = +6.437 Hz`, `34/40`; `T_sel = +0.5274`, `40/40`; `aaab_max_p3_eneg = 0.0500`).
- **Preserved residuals & negatives:** `expch_lo_v1_matched = -0.417 Hz` (`p_sf = 0.0459`, negative direction on area-averaged `V1`); `expch_lo_v1_ch_nostd = +1.441 Hz` (`p_sf = 0.00509`) and `pure_ssa_v1_ch_nostd = +1.476 Hz` (`p_sf = 0.00343`, leaving `pure_ssa_sstd_ablation = +1.059 Hz, p_sf = 0.129` NS); small `nov_go_pfc_noctx = +0.495 Hz` (`p_sf = 0.00128`, vs `+6.437 Hz` context ablation); ephaptic contrasts NS (`ephaptic_aaab = +0.521 Hz, p_sf = 0.134`; `ephaptic_aaac = -1.845 Hz, p_sf = 0.0725`).

## 4. Visualizations (`V0–V3`, all generated)

- **V0:** [`figures/large_r6_v5_v0_schematic.png`](figures/large_r6_v5_v0_schematic.png) — 7-area schematic (`mg=0.32, kd=70 pA`, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`, `210 KB`).
- **V1:** [`figures/large_r6_v5_v1_spont_raster.png`](figures/large_r6_v5_v1_spont_raster.png) — 1.0 s spontaneous raster (`seed = 16431`, `168 KB`).
- **V2:** [`figures/large_r6_v5_v2_closed_loop.png`](figures/large_r6_v5_v2_closed_loop.png) — Closed-loop `AAAC_nov_go` demo (`seed = 16431`, `433 KB`).
- **V3:** [`figures/large_r6_v5_v3_atlas.png`](figures/large_r6_v5_v3_atlas.png) — Multi-seed 3-panel atlas (`passed = True`, `seeds = 16431..16470`, `88 KB`).

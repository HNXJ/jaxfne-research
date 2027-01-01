# Pre-Execution Specification: Tier 4 `Extra` — Rung 6 (`fixation fourglo`, EGM `v1`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Extra R5 v2` `QUALIFIED` (`origin/dev@7871d6fd`, `6/6` PASS / `10/10` keys, `0/270` aborts, `29/32`)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("extra")`, `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges)  
**Seed firewall:** Fresh disjoint development seeds **`EXTRA_R6_DEV_SEEDS_20 = [17431..17450]`** (`dt = 0.05 ms` on `[17431..17436]`; strictly disjoint from `Extra R1–R2` `[17101..17120]`, locked confirmatory `[17127..17134]`, diagnostic `[17135..17138]`, `R3 v1`/`R4 v1` `[17141..17170]`, legacy reserved `[17171..17210]`, and `R1 v2`/`R3 v2–v3`/`R4 v2–v4`/`R5 v1–v2` `[17301..17430]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r6_fourglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r6_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen EGM and Phase 0 Controller Selection (`[17135..17138]`)

- **Frozen `EGMParams()` (100% unchanged vs `Lite R6 v4`, `Mid R6`, and `Large R6 v1–v5`):** `V1(M)` afferent, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, `x_static_nostd = 0.65`.
- **Timeout margin preservation:** `run_extra_fourglo_egm_trial` honors `r4.max_total_s - r4.active_duration_s = 14.0 s` (`30.7 s` total on `16.7 s` FourGLO `n_active = 835` trials, vs `30.6 s` on `16.6 s` `R4`/`R5` trials) instead of the hardcoded `+ 7.0 s` in `lite_r6_egm.py:299`, while matching `run_adexeph_fourglo_egm_trial` bit-for-bit under `LiteR6Params()`.
- **Phase 0 controller pilot (`[17135..17138]`, `8` core conditions × `3` configs = `96` trials, `0/96` aborts):**

| Config (`kp, mg, kd`) | `done` / `ab` | `max_r50` | `maxR` (Hz) | `LO` (`sSTD abl`) | `T_sel` | `NoStim` (`yh`, `e`) | `Rep GO` [`lag4`] | `Nov GO` [`lag4`] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `320, 0.20, 55` | `32/32` / `0` | `0.690` | `16.4` | `+1.22` (`-1.56`) | `+0.586` | `(0.000, 0.000)` | `+6.21` [`+2.13`] | `+8.81` [`+2.82`] |
| **`320, 0.24, 70` (selected)** | **`32/32` / `0`** | **`0.669`** | **`15.7`** | **`+4.51` (`+3.47`)** | **`+0.679`** | **`(0.000, 0.000)`** | **`+6.47` [`+1.82`]** | **`+10.81` [`+5.56`]** |
| `180, 0.25, 70` | `32/32` / `0` | `0.778` | `15.8` | `+0.52` (`-1.91`) | `+0.658` | `(0.000, 0.000)` | `+6.47` [`+2.13`] | `+10.37` [`+4.56`] |

`kp = 320.0, mg = 0.24, kd = 70.0` achieves the lowest `max_r50` (`0.669`), lowest `maxR` (`15.7 Hz`), highest `T_sel` (`+0.679`), tied-highest `Rep GO` / highest `Nov GO` (`+6.47 / +10.81 Hz`), and is the only config with positive `LO_sstd_abl` (`+3.47 Hz`). Primary readout uses unshifted `s0:s1` (`[0, 160) ms`); `ev_lag` (`EXTRA_R3_AREA_LAG_STEPS`) is logged alongside as a non-gating companion diagnostic.

- **Sample size (`n = 20`):** `300` main `dt = 0.1 ms` trials (`15` `FOURGLO_CONDITIONS` × `20` seeds) + `30` `dt = 0.05 ms` trials (`5` conditions × `[17431..17436]`) = `330` total trials.

## 2. Qualification Gates (`ER6-G1..ER6-G6`, Exact Unchanged `Lite/Mid/Large R6` Thresholds)

- **`ER6-G1_closure_determinism_firewall`:** `300/300` completed, `0` aborts, `all_finite`, `max_r50 < 1.0`, `max_cell_rate < 40.0 Hz`, `repeat_diff == 0.0`, `g_om_pA == 0.0`, `eph_cross_area_edges == 0`.
- **`ER6-G2_adaptation_lo_sstd`:** `expch_lo_v1_ch > 0.0` (`p_sf < 0.05`) and `expch_lo_sstd_ablation > 0.0` (`p_sf < 0.05`).
- **`ER6-G3_context_selectivity_nostim`:** `t_selectivity_aaab > 0.0` (`p_sf < 0.05`), `t_ab_vs_nostim > 0.0` (`p_sf < 0.05`), `nostim_yh_max_ev < 0.05`, `nostim_e_sum_ev < 0.05`.
- **`ER6-G4_go_dissociation_noctx`:** `rep_go_pfc > 0.0`, `rep_go_ctx_ablation > 0.0`, `nov_go_pfc > 0.0`, `nov_go_ctx_ablation > 0.0` (all `p_sf < 0.05`).
- **`ER6-G5_dt005_robustness`:** `30/30` completed, `0` aborts, `all_finite`, `max_cell_rate < 40.0 Hz`, `dt005_t_selectivity > 0.0`, `dt005_nostim_yh_max_ev < 0.05`.
- **`ER6-G6_ephaptic_audit_and_viz`:** All 4 `V0–V3` PNGs saved and non-empty with relative paths, Tol wine `#882255` for `TE`, `V2` `pad = 28`, and dynamic `V2` abort count.

Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.

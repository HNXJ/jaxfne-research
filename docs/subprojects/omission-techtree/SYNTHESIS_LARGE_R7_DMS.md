# Synthesis: Tier 3 `Large` — Rung 7 (`fixation dms`, EGM-WM Dwell-Schmitt `v1`) — **`QUALIFIED`**

**Date:** 2026-12-31  
**Author:** HN  
**Status:** **`QUALIFIED`** (**`6/6` gates PASS**, `660/660` `dt = 0.1 ms` completed, **`0` aborts**, `max_r_50 = 0.7675`, `dt = 0.05 ms` `30/30` completed with `0` aborts; zero-shot carryover on first execution)  
**Pre-exec freeze SHA:** `2e983fec` (parent `Large R6 v5` `QUALIFIED` at `c7f0e3fc`; `Mid R7 v2` `QUALIFIED`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 315` across `V1→V2→V4→TEO→LIP→FEF→PFC`, `5474` ephaptic pairs, `0` cross-area ephaptic edges)  
**Receipt:** [`works/fixation-oglo/data/techtree_large_r7_dms_v1.json`](../../../works/fixation-oglo/data/techtree_large_r7_dms_v1.json) (`elapsed_s = 1193.71 s`, zero `NaN`/`Infinity` tokens)  
**Seeds:** `LARGE_R7_DEV_SEEDS_20 = [16261..16280]` (`dt = 0.05 ms` on `[16261..16266]`; locked confirmatory `[16127..16134]` untouched)  
**Frozen carryover:** `LARGE_R7_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS` (`motor_gain = 0.32`, `kd_sens_pA = 70.0`) + `LARGE_R7_PARAMS == MID_R7_V2_PARAMS` (`g_wm_pA = 25.0`, `g_choice_pA = 160.0`, `onset_mode = "schmitt"`, `dwell_steps = 2`, `g_om_pA = 0.0`).  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`LR7-G1..LR7-G6`, Exact Unchanged `Lite R7 v3` / `Mid R7 v2` Thresholds)

| Gate | Status | Evidence (`n = 20`, `[16261..16280]`) |
|---|---|---|
| `LR7-G1_closure_determinism_firewall` | **`PASS`** | `660/660` completed, **`0` aborts**, `all_finite = True`, `max_r_50 = 0.7675`, `max_cell_rate_hz = 24.69 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `LR7-G2_nostim_silence_no_premature_comp` | **`PASS`** | `nostim_max_m_wm = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `LR7-G3_delay_retention_distractor_immunity` | **`PASS`** | `delay_m_wm_sel_d100 = +0.8752` (`20/20`, `p_sf = 1.91e-6`); `delay_m_wm_sel_dist = +0.8189` (`20/20`, `p_sf = 1.91e-6`); `dist_max_m_wm_other = 0.0` |
| `LR7-G4_neural_match_nonmatch_comparison` | **`PASS`** | `comp_match_d100 = +0.6811` (`20/20`, `p_sf = 1.91e-6`); `comp_nonmatch_d100 = +0.6962` (`20/20`, `p_sf = 1.91e-6`); `pfc_s_choice_nm_minus_m_d100 = +1.3125 Hz` (`18/20`, `p_sf = 3.05e-5`) |
| `LR7-G5_unconfounded_behavior_and_ablations` | **`PASS`** | `y_ortho_acc = 0.975`, `delta_px_nm_minus_m_y_d100 = +0.0465` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nowm = +0.0448` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nocomp = +0.0467` (`20/20`, `p_sf = 1.91e-6`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0`, `delay_m_wm_sel_y_nocomp = +0.8752` |
| `LR7-G6_dt005_robustness` | **`PASS`** | `30/30` completed (`[16261..16266]`), `0` aborts, `all_finite = True`, `max_cell_rate_hz = 22.64 Hz`, `nostim_max_m_wm = 0.0`, `d100_delay_m_wm_sel = +0.8742` |

## 2. Accuracy, Contrasts & Preserved Negatives (`n = 20`, Exact Two-Sided Sign-Flip `p_sf`)

- **Accuracy:** `y_ortho_acc = 0.975`, `d100_all_pairs = 0.7375`, `y_d060_acc = 0.975`, `y_d180_acc = 0.925`, `y_dist_acc = 0.950`, `y_nowm_acc = 0.475`, `y_nocomp_acc = 0.425`, `y_alpha0_acc = 0.975`.
- **Behavioral contrasts (`delta_px_nm_minus_m`):**
  - `d100 = +0.0326` (`SD 0.0111`, `20/20`, `p_sf = 1.91e-6`)
  - `y_d100 = +0.0465` (`SD 0.0137`, `20/20`, `p_sf = 1.91e-6`)
  - `y_d060 = +0.0458` (`SD 0.0147`, `20/20`, `p_sf = 1.91e-6`)
  - `y_d180 = +0.0348` (`SD 0.0181`, `19/20`, `p_sf = 3.81e-6`)
  - `y_dist = +0.0463` (`SD 0.0217`, `19/20`, `p_sf = 3.81e-6`)
  - `y_nowm = +0.0017` (`SD 0.0041`, `12/20`, `p_sf = 0.0863`, NS)
  - `y_nocomp = -0.0002` (`SD 0.0047`, `10/20`, `p_sf = 0.8624`, NS)
  - `y_alpha0 = +0.0574` (`SD 0.0238`, `20/20`, `p_sf = 1.91e-6`)
- **Ablations & retention:** `ablation_y_nowm = +0.0448` (`SD 0.0136`, `20/20`, `p_sf = 1.91e-6`); `ablation_y_nocomp = +0.0467` (`SD 0.0126`, `20/20`, `p_sf = 1.91e-6`); `delay_m_wm_sel_d100 = +0.8752` (`SD 0.0008`, `20/20`); `delay_m_wm_sel_dist = +0.8189` (`SD 0.0012`, `20/20`); `delay_m_wm_sel_y_nocomp = +0.8752` (`SD 0.0013`, `20/20`). `CC_D180`: `delay_m_wm_s_mean = 0.7663` (`> m_lock = 0.70`), `max_r_50 = 0.6434`.
- **Negative spiking-delay finding (reported honestly):** `delay_pfc_m_sel_d100 = -0.4107 Hz` (`SD 0.8432`, `7/20` positive, `p_sf = 0.0452`), mirroring `Mid R7 v2` (`-0.4405 Hz`, `p_sf = 0.00304`). Because `NoStim` is `0.0000 Hz` while `NoWM_CC` is `-1.0952 Hz` (vs `CC_D100 = -0.7619 Hz` and `NoComp_CC = -0.8571 Hz`), the negative selectivity reflects post-sample adaptation suppression rather than `m_wm`-driven persistent excitatory delay firing.

## 3. Mechanistic Scope & Boundary

This qualification establishes within-model sufficiency and ablation necessity for the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 315`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle `m_wm` buffer and multiplicative match/nonmatch comparator). It does **not** establish spiking-only endogenous persistent delay activity (note `delay_pfc_m_sel_d100 = -0.4107 Hz`), biophysical uniqueness, or biological validation.

## 4. Visualizations (`V0–V3`, with `V1`/`V3` Self-Improvements)

- **V0:** [`figures/large_r7_v1_v0_schematic.png`](figures/large_r7_v1_v0_schematic.png) — 7-area schematic (`mg=0.32 · kd=70 pA · g_wm=25 pA · g_choice=160 pA · g_om=0`, `207 KB`).
- **V1:** [`figures/large_r7_v1_v1_spont_raster.png`](figures/large_r7_v1_v1_spont_raster.png) — 1.0 s spontaneous raster (`seed = 16261`, above-axes legend, `173 KB`).
- **V2:** [`figures/large_r7_v1_v2_closed_loop.png`](figures/large_r7_v1_v2_closed_loop.png) — Closed-loop `CD_D100` vs `CC_D100` demo (`seed = 16261`, `214 KB`; note a brief ~`0.09` late-delay `d_nonmatch` blip at `t ≈ 3.9 s` prior to Test at `4.1 s`, `sample_d_max = 0.0` across all 33 conditions).
- **V3:** [`figures/large_r7_v1_v3_atlas.png`](figures/large_r7_v1_v3_atlas.png) — 3-panel atlas with `95% CI` error whiskers matching receipt `ci95_high - mean` (`passed = True`, `seeds = 16261..16280`, `98 KB`).

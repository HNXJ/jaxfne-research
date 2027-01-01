# Synthesis: Tier 4 `Extra` — Rung 7 (`fixation dms`, EGM-WM Dwell-Schmitt `v1`) — **`QUALIFIED`**

**Date:** 2027-01-01  
**Author:** HN  
**Verdict:** **`QUALIFIED`** (**`6/6` gates PASS**, `660/660` `dt = 0.1 ms` + `30/30` `dt = 0.05 ms` completed, **`0/690` aborts**, `max_r_50 = 0.6718`; zero-shot carryover on first execution)  
**Pre-exec freeze SHA:** `cd80a8f9` (parent `Extra R6 v2` `QUALIFIED` at `680e7c92`; `Lite R7 v3` `DMS_V3_PARAMS`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 450` across `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `7820` ephaptic pairs, `0` cross-area ephaptic edges)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r7_dms_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r7_dms_v1.json) (`elapsed_s = 2143.90 s`, strict JSON with zero `NaN`/`Infinity`)  
**Seeds:** `EXTRA_R7_DEV_SEEDS_20 = [17511..17530]` (`dt = 0.05 ms` on `[17511..17516]`; locked confirmatory `[17127..17134]` untouched)  
**Zero-shot carryover:** `EXTRA_R7_BASE_PARAMS == EXTRA_R6_BASE_PARAMS` (`kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0`) + unmodified frozen `DMS_V3_PARAMS` (`g_wm_pA = 45.0`, `g_choice_pA = 160.0`, `onset_mode = "schmitt"`, `y_hi = 0.40`, `y_lo = 0.10`, `dwell_steps = 2`, `g_om_pA = 0.0`).  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`ER7-G1..ER7-G6`, Exact Unchanged `Lite/Mid/Large R7` Thresholds)

| Gate | Status | Evidence (`n = 20`, `[17511..17530]`) |
|---|---|---|
| `ER7-G1_closure_determinism_firewall` | **`PASS`** | `660/660` completed, **`0` aborts**, `all_finite = true`, `max_r_50 = 0.6718`, `max_cell_rate_hz = 26.73 Hz`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` |
| `ER7-G2_nostim_silence_no_premature_comp` | **`PASS`** | `nostim_max_m_wm = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0` |
| `ER7-G3_delay_retention_distractor_immunity` | **`PASS`** | `delay_m_wm_sel_d100 = +0.8754` (`20/20`, `p_sf = 1.91e-6`); `delay_m_wm_sel_dist = +0.8189` (`20/20`, `p_sf = 1.91e-6`); `dist_max_m_wm_other = 0.0` |
| `ER7-G4_neural_match_nonmatch_comparison` | **`PASS`** | `comp_match_d100 = +0.6586` (`20/20`, `p_sf = 1.91e-6`); `comp_nonmatch_d100 = +0.6986` (`20/20`, `p_sf = 1.91e-6`); `pfc_s_choice_nm_minus_m_d100 = +2.3646 Hz` (`18/20`, `p_sf = 3.43e-5`) |
| `ER7-G5_unconfounded_behavior_and_ablations` | **`PASS`** | `y_ortho_acc = 1.000`, `delta_px_nm_minus_m_y_d100 = +0.0418` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nowm = +0.0409` (`20/20`, `p_sf = 1.91e-6`), `ablation_y_nocomp = +0.0407` (`20/20`, `p_sf = 1.91e-6`), `nowm_max_d = 0.0`, `nocomp_max_d = 0.0`, `delay_m_wm_sel_y_nocomp = +0.8752` |
| `ER7-G6_dt005_robustness` | **`PASS`** | `30/30` completed (`[17511..17516]`), `0` aborts, `all_finite = true`, `max_cell_rate_hz = 24.91 Hz`, `nostim_max_m_wm = 0.0`, `d100_delay_m_wm_sel = +0.8752` |

## 2. Paired vs Single-Trial Fixed-Threshold Accuracy (`TECH_TREE.md` §6)

- **Paired within-seed discrimination (`accuracy`, gating convention):**
  - `y_ortho_acc = 1.000`, `d100_all_pairs = 0.7625`, `y_d060_acc = 0.975`, `y_d180_acc = 0.925`, `y_dist_acc = 1.000`, `y_nowm_acc = 0.600`, `y_nocomp_acc = 0.425`, `y_alpha0_acc = 0.975`.
- **Single-trial fixed-threshold balanced accuracy (`single_trial_fixed_threshold`, non-gating, `NM > 0.0`, `M <= 0.0`):**

| Split | Metric | `TNR` (`n_match`) | `TPR` (`n_nonmatch`) | `balanced_acc` |
|---|---|---:|---:|---:|
| `y_d100` | `delta_px` | `0.6500` (`40`) | `0.9000` (`40`) | **`0.7750`** |
| `y_d060` | `delta_px` | `0.6750` (`40`) | `0.8000` (`40`) | `0.7375` |
| `y_d180` | `delta_px` | `0.8000` (`40`) | `0.7750` (`40`) | `0.7875` |
| `y_dist` | `delta_px` | `0.5000` (`20`) | `0.8000` (`20`) | `0.6500` |
| `y_nowm` | `delta_px` | `0.5250` (`40`) | `0.5250` (`40`) | `0.5250` |
| `y_nocomp` | `delta_px` | `0.4000` (`40`) | `0.6000` (`40`) | `0.5000` |
| `y_alpha0` | `delta_px` | `0.9000` (`40`) | `0.6250` (`40`) | `0.7625` |
| `y_d100` | `test_pfc_s_choice` | `0.7750` (`40`) | `0.5500` (`40`) | `0.6625` |
| `y_dist` | `test_pfc_s_choice` | `0.8500` (`20`) | `0.4000` (`20`) | `0.6250` |

Single-trial fixed-threshold accuracy on `y_d100` (`0.7750`) is well above chance and collapses to chance under `NoWM` (`0.5250`) and `NoComp` (`0.5000`), while remaining strictly lower than paired within-seed discrimination (`1.000`).

## 3. Contrasts, Preserved Residuals & Disclosures (`n = 20`, Exact `2^20` Sign-Flip `p_sf`)

Note: shared `_summary_stats` uses Wald `z = 1.96` rather than `t_{0.975,19} = 2.0930` for `ci95_low`/`ci95_high`; no gate reads `ci95`.

- **Behavioral contrasts (`delta_px_nm_minus_m`):**
  - `d100 = +0.028251` (`SD 0.006612`, `SE 0.001478`, `CI95 [+0.025353, +0.031149]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_d100 = +0.041848` (`SD 0.013279`, `SE 0.002969`, `CI95 [+0.036029, +0.047668]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_d060 = +0.039921` (`SD 0.012765`, `SE 0.002854`, `CI95 [+0.034326, +0.045515]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_d180 = +0.033367` (`SD 0.013894`, `SE 0.003107`, `CI95 [+0.027278, +0.039456]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_dist = +0.040156` (`SD 0.013916`, `SE 0.003112`, `CI95 [+0.034057, +0.046255]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_alpha0 = +0.043622` (`SD 0.015866`, `SE 0.003548`, `CI95 [+0.036668, +0.050575]`, `20/20`, `p_sf = 1.91e-6`)
  - `y_nowm = +0.000924` (`SD 0.002680`, `SE 0.000599`, `CI95 [-0.000251, +0.002098]`, `12/20`, `p_sf = 0.1406`, NS)
  - `y_nocomp = +0.001174` (`SD 0.002546`, `SE 0.000569`, `Wald CI95 [+0.000058, +0.002290]`, `14/20`, `p_sf = 0.05309`, NS; exact `t_{19}` CI `[-0.000018, +0.002365]` includes `0`)
- **Ablations & retention:** `ablation_y_nowm = +0.040925` (`SD 0.012316`, `20/20`, `p_sf = 1.91e-6`); `ablation_y_nocomp = +0.040674` (`SD 0.011752`, `20/20`, `p_sf = 1.91e-6`); `delay_m_wm_sel_d100 = +0.875359` (`SD 0.000882`, `20/20`); `delay_m_wm_sel_dist = +0.818870` (`SD 0.001393`, `20/20`); `delay_m_wm_sel_y_nocomp = +0.875249` (`SD 0.001001`, `20/20`). `CC_D180`: `delay_m_wm_s_mean = 0.7661` (`> m_lock = 0.70`), `max_r_50 = 0.5935`.
- **Spiking-delay finding (reported honestly):** `delay_pfc_m_sel_d100 = +0.2659 Hz` (`SD 0.9925`, `9/20` positive, `p_sf = 0.2526`, NS). Unlike `Mid R7 v2` (`-0.4405 Hz`) and `Large R7 v1` (`-0.4107 Hz`) at `g_wm = 25 pA`, `Extra R7 v1` at `g_wm = 45 pA` is not significantly negative, but does **not** establish spiking-only persistent excitatory delay firing (`NoWM_CC = -0.3810 Hz`, `NoComp_CC = +0.5714 Hz`, `CC_D100 = +0.5714 Hz`, `NoStim = +0.0476 Hz`; short-delay `D060` remains negative: `CC_D060 = -3.3333 Hz`, `DD_D060 = -3.5556 Hz`).
- **Visual delay-period comparator blips:** In `V2` (`seed = 17511`, `CD_D100`), brief transient `d_nonmatch` blips occur during the delay (`~0.32` at `~3.28 s`, `~0.25` at `~3.52 s`, `~0.14` at `~4.06 s`) before Test onset at `4.1 s`; `sample_d_max = 0.0` across all 33 conditions checks only `[s_on, s_on + 8)` (`0.16 s` post-sample-onset) and does not bound `[s_on + 8, t_on)`.
- **Ephaptic check:** `y_alpha0 = +0.0436` matches `y_d100 = +0.0418` (`y_alpha0_acc = 0.975` vs `y_ortho_acc = 1.000`; `Alpha0_CC`/`CD` `delay_m_wm_s_mean = 0.8320` vs `Alpha0_DD`/`DC = 0.8750`, consistent with 1/20 seed missing `C` latch under `alpha = 0`); no ephaptic DMS advantage is claimed.

## 4. Mechanistic Scope & Boundary

This qualification establishes within-model sufficiency and ablation necessity for the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 450`, `dt = 0.1 ms` spiking network coupled to the strictly causal `m_wm` buffer and multiplicative match/nonmatch comparator, cleared on the environmental `TrialState.ITI` phase cue per `TECH_TREE.md` §6). It does **not** establish spiking-only endogenous persistent delay activity, biophysical uniqueness, or biological validation.

## 5. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/extra_r7_v1_v0_schematic.png`](figures/extra_r7_v1_v0_schematic.png) — 10-area schematic (Tol wine `#882255` for `TE`, `kp=320, mg=0.24, kd=70 pA, acq_m=14 s, g_wm=45 pA, g_choice=160 pA, g_om=0`; `0 cross-area / 7820 pairs`).
- **V1:** [`figures/extra_r7_v1_v1_spont_raster.png`](figures/extra_r7_v1_v1_spont_raster.png) — 1.0 s spontaneous raster (`Extra R7 v1` title, `seed = 17511`, `max = 15.0 Hz`, `v_corr = 0.3386`, above-axes legend).
- **V2:** [`figures/extra_r7_v1_v2_closed_loop.png`](figures/extra_r7_v1_v2_closed_loop.png) — Closed-loop `CD_D100` vs `CC_D100` (`seed = 17511`, `aborts CD=0, CC=0`, `lower right` legend zero overlap, delay blips disclosed above).
- **V3:** [`figures/extra_r7_v1_v3_atlas.png`](figures/extra_r7_v1_v3_atlas.png) — 3-panel atlas with `95% CI` whiskers (`passed = True`, `seeds = 17511..17530`).

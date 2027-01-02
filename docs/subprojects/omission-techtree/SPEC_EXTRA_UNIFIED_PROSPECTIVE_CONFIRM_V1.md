# Prospective Confirmation Specification: Tier 4 Extra Unified `θ*_Extra` (`EXTRA_UNIFIED_PROSPECTIVE_CONFIRM_V1`)

- **Author:** HN
- **Status:** **PROPOSED / FROZEN — AWAITING EXPLICIT OWNER SINGLE-SHOT AUTHORIZATION (DO NOT EXECUTE)**
- **Developmental Baseline:** `HNXJ/jaxfne-research@dev@01cce506995789f81483ffc64d3804e42032d365` (`EXTRA_UNIFIED_V1`, `7/8` hard gates `PASS`, `0` aborts, `all_finite = true`; `U-G3` `PFC h_drop_n_pos = 17/20` preserved honestly as `PARTIAL_NEGATIVE`)
- **Frozen Reference Module:** `jomission/omission_techtree/extra_unified_theta.py` (`SHA-256 = 760ba38529afc88b51042e653c3c157f7183539c7143aea336239d47d31c80f8`)
- **Confirmatory Runner:** `jomission/omission_techtree/extra_unified_confirm.py`
- **Unit Tests:** `tests/test_omission_techtree_extra_unified_confirm.py`
- **Locked Fresh Confirmation Cohort:** `EXTRA_CONF_SEEDS_8 = [17127, 17128, 17129, 17130, 17131, 17132, 17133, 17134]` (`n = 8` independent network realizations; **strictly disjoint** from all developmental seeds and **permanently retired** immediately upon single-shot execution)
- **Firewall & Integrity:** `empirical_omission_data_accessed = false` · zero `TrialState.ITI` oracle resets in `C-R7`/`C-R8`/`C-G8` · zero oracle stimulus flags · zero parameter adjustment, architecture substitution, or selective seed exclusion after confirmation begins · `adexeph_tfne.py::validate_techtree_seeds` remains unmodified.

---

## 1. Frozen Architecture & Parameter Vector (`θ*_Extra`)

10-area laminar `AdexEph TFNE` (`V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450` = `360 E + 90 PV`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges, `dt = 0.1 ms`, `decay = "exp"`, `alpha = 0.02 1/ms` vs `0.0`, `jaxfne==0.5.20`, CPU):

| Parameter | Frozen Value | Source |
|---|---:|---|
| `kp_sens_pA` | `320.0` | `EXTRA_UNIFIED_R1_PARAMS` |
| `motor_gain` | `0.24` | `EXTRA_UNIFIED_R1_PARAMS` |
| `kd_sens_pA` | `70.0` | `EXTRA_UNIFIED_R1_PARAMS` |
| `acq_margin_s` | `14.0` (`max_total_s = 30.6 s`) | `EXTRA_UNIFIED_R4_PARAMS` |
| `r3.flash_pA` | `250.0` | `EXTRA_UNIFIED_R3_PARAMS` |
| `r4.e_lag_steps` | `4` (`80 ms`) | `EXTRA_R4_E_LAG_STEPS` |
| `r5` (`kappa_osc`, `om_lag`, `om_win_offset`, `w_conc_thr`) | `0.85`, `2`, `4`, `0.10` | `EXTRA_UNIFIED_R5_PARAMS` |
| `g_wm_pA`, `g_choice_pA` | `45.0`, `160.0` | Unmodified `DMS_V3_PARAMS` / `GDMSParams()` |
| `obs_event_clear` (`comp_thr`, `dwell`, `quiet`) | `GDMSParams().y_hi = 0.40`, `2`, `50` (`1000 ms`, `y_l2 < 0.40`) | `EXTRA_UNIFIED_V1` runtime |

---

## 2. Primary Inferential Unit & Statistical Rules

- **Primary inferential unit:** Independent network realization (`seed`, `n = 8`). Trials and neurons are never pooled across seeds for hypothesis testing.
- **Exact inference (`exact_sign_flip_n8`):** Exact two-sided sign-flip permutation test enumerating all `2^8 = 256` sign assignments (minimum attainable two-sided `p_sf = 2/256 = 0.0078125`), paired with exact Student `t_7` 95% confidence intervals (`t_{0.975, 7} = 2.3646242510102993`, matching `lite_r1_fixation.py:58`) and Cohen's `d_z = mean / sd`.
- **Non-equivalence rule:** Nonsignificance never establishes absence or equivalence. Every null, partial, or power-limited readout reports its point estimate, 95% `t_7` CI, `d_z`, and exact `p_sf`.

---

## 3. Pre-Registered Primary Endpoints (`C-R1..C-R8` + `C-G8`)

| Gate | Rung / Task | Primary Pass Criteria (`n = 8`, `EXTRA_CONF_SEEDS_8`, Zero Relaxation) |
|---|---|---|
| `C-R1` | `R1` Fixation | `8/8` completed (`0` incomplete), `mean_active_error < 0.50`, `alpha = 0` bitwise parity (`verify_alpha0_bitwise_parity`, seed `17127`, `0.0`), physiological mean E rate in `[2.0, 20.0] Hz`, repeat-run `max_rel_diff == 0.0` (seed `17127`), `all_finite`. |
| `C-R2` | `R2` Flash | `8/8` completed (`0` incomplete), all 10 areas evoked E `> 0` (`p_sf < 0.05`), strictly monotonic mean `t20` across all `9/9` successive hops (`Spearman rho == 1.0`), `t20(PFC) > t20(V1)` (`p_sf == 0.0078125`). Per-hop raw `p_sf` recorded verbatim. |
| `C-R3` | `R3` Habituation | `0` aborts; all 10 areas `h_drop > 2.0 Hz (p_sf < 0.05)`, `h_drop(sSTD) − h_drop(NoSTD) > 1.5 Hz (p_sf < 0.05)`, `rec > 1.0 Hz (p_sf < 0.05)`. *Non-gating sensitivity readout:* `PFC h_drop_n_pos / 8` and `min_area_n_pos / 8` (preserves `EXTRA_UNIFIED_V1`'s `PFC 17/20` boundary). |
| `C-R4` | `R4` GLO | `0` aborts; `V1 LO > 0 (p_sf < 0.05)` and `LO(Full) > LO(NoSTD) (p_sf < 0.05)`; `PFC GO > 0 (p_sf < 0.05)` and `GO(Full) > GO(C0) (p_sf < 0.05)`; `H×O = (PFC_GO − V1_GO) − (PFC_LO − V1_LO) > 0 (p_sf < 0.05)`; `e_B(dev − std) > 0 (p_sf < 0.05)` and `e_A(dev − std) > 0 (p_sf < 0.05)` (`e_B − e_A` recorded verbatim). |
| `C-R5` | `R5` OGLO | `0` aborts; `NoStim p_temp < 0.05`; `AO−NS > 0`, `BO−NS > 0`, `AO−Jitter > 0`, `AO−CoOmit > 0` (all `p_sf < 0.05`); `id_flip(AAAA−AAAB) > 0 (p_sf < 0.05)` and `id_flip(Full) > id_flip(C0) (p_sf < 0.05)`. *Non-gating boundary readout:* `pfc_aaaa_omit_minus_aaa__std` (`mean`, `t_7 CI`, `d_z`, `p_sf`) & `p_temp` comparison. |
| `C-R6` | `R6` FourGLO EGM | `0` aborts, `max_r50 < 1.0`; `T_sel > 0.30 (p_sf < 0.05)`, `NoStim yhat_max_ev == 0.0`, `expch_lo_v1_ch > 0 (p_sf < 0.05)`, `rep_go_pfc > 0 (p_sf < 0.05)`, `nov_go_pfc > 0 (p_sf < 0.05)`, `NoCtx` collapses `rep_go` & `nov_go` (`p_sf < 0.05`). *Non-gating power-limited secondary readout:* `expch_lo_sstd_ablation` (`d ≈ 0.64`, `~35%` power at `n = 8`). |
| `C-R7` | `R7` DMS (`no_iti_reset=True`) | `0` aborts; `wm_d100 > 0.70`, `wm_dist > 0.60` (both `max(other)` selectivity, zero `TrialState.ITI` reset on all conditions), paired `y_ortho_acc >= 0.875`, `y_dist_acc >= 0.875`, `d_diff(CD−CC) > 0 (p_sf < 0.05)`, `delta_px(CD−CC) > 0 (p_sf < 0.05)`, fixed-threshold `thr = 0.0` `st_bacc >= 0.70` (`NoWM <= 0.625`, `10/16` discrete `n=8` step). |
| `C-R8` | `R8` GDMS (`no_iti_reset=True`) | `0` aborts; `cos_y >= 0.95`, `cos_ac >= 0.90`, `rho_d >= 0.90`, `rho_dpx >= 0.90`, diagonal `AC_BD − AC_AC > 0 (p_sf == 0.0078125)`, fixed-threshold `thr = 0.0` `st_bacc >= 0.70` (`NoWM, NoComp <= 0.625`, `10/16` discrete `n=8` step). |
| `C-G8` | 2-trial Continuity (`1400 ms` gap, zero `ITI` reset) | `0` aborts; Arm A `0` clears; Arm B clears `>= 7/8 AA` and `>= 7/8 AB` inside gap `[t1_end, s2_on)`; `0/32` false clears and exact `0.0` parity vs `run_extra_gdms_trial` on `D180_CC`, `D180_CD`, `CAC_dist`, `CAD_dist`; Arm B `t2_cos_A >= 0.90`, `AB−AA d_diff > 0 (p_sf == 0.0078125)`, `AB−AA delta_px > 0 (p_sf < 0.05)`, `t2_st_bacc >= 0.70`, `rescue_cos_A > 0` & `rescue_d_sep > 0` (both `p_sf == 0.0078125`). |

---

## 4. Fail-Closed Execution, Archiving & Permanent Seed Retirement

1. `run_extra_unified_prospective_confirm` refuses to run unless **explicit** `owner_authorized_single_shot=True` is supplied (`PermissionError`).
2. Refuses to overwrite an existing `works/fixation-oglo/data/techtree_extra_unified_prospective_confirm_v1.json` (`FileExistsError`).
3. Verifies `assert_unified_param_identity()`, exact `SHA-256` match of `jomission/omission_techtree/extra_unified_theta.py`, and exact `seeds == EXTRA_CONF_SEEDS_8` before launching any simulation.
4. Archives **all** outcomes verbatim — including passes, partials, negatives, and inconclusive readouts — and permanently retires `EXTRA_CONF_SEEDS_8 = [17127..17134]` from all future blind confirmation.

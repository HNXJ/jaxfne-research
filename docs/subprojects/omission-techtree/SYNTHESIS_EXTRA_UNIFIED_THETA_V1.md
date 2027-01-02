# Synthesis: Tier 4 Extra Unified `θ*_Extra` Consolidation (`EXTRA_UNIFIED_V1`)

**Author:** HN  
**Verdict:** **`PARTIAL_NEGATIVE` (`7 / 8` hard gates `PASS`, `0` aborts across all executed trials, `all_finite = true`, `max_rel_diff = 0.0` on `U-R1..U-R5`)**  
**Frozen spec / code commit:** `84c064df6edac8d28796fc12a3d09ac11cd160b9` (parent `30fd400a`, `32/32` complete)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_unified_v1.json`](../../../works/fixation-oglo/data/techtree_extra_unified_v1.json)  
**Engine:** `jaxfne==0.5.20`, `jax==0.11.2`, CPU (`dt = 0.1 ms`, `decay = "exp"`, `XLA` persistent cache enabled)  
**Firewall:** `empirical_omission_data_accessed = false` · zero `TrialState.ITI` oracle hooks in `U-G7`/`U-G8` · locked confirmatory seeds `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]` untouched.

## 1. Unified Parameter Vector (`θ*_Extra`)

One single frozen parameter configuration was tested across all 8 rungs (`R1–R8`) on 10-area `Extra` (`V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges):

- `kp_sens_pA = 320.0`, `motor_gain = 0.24`, `kd_sens_pA = 70.0`, `acq_margin_s = 14.0` (`max_total_s = 30.6 s`)
- `r3.flash_pA = 250.0`, `r4.e_lag_steps = 4` (`80 ms`), `r5` (`kappa_osc = 0.85`, `om_lag = 2`, `om_win_offset_steps = 4`, `w_conc_thr = 0.10`)
- `g_wm_pA = 45.0`, `g_choice_pA = 160.0` (exact carryover of `EXTRA_R6_BASE_PARAMS == EXTRA_R7_BASE_PARAMS == EXTRA_R8_BASE_PARAMS`)
- `obs_event_clear`: `comp_clear_thr = GDMSParams().y_hi = 0.40`, `comp_dwell_steps = GDMSParams().dwell_steps = 2`, hysteretic quiescence `y_l2 < 0.40`, `quiet_clear_steps = 50` (`1000 ms`). *(Spec/docstring erratum note: frozen `SPEC_EXTRA_UNIFIED_THETA_V1.md` prose and the `obs_event_clear_step` docstring at `extra_unified_theta.py:194` wrote `y_hi = 0.35`; the executable code dynamically read `GDMSParams().y_hi = 0.40`, recorded verbatim in `theta_star.obs_clear_comp_thr`.)*

## 2. Hard-Gate Scorecard (`U-G1..U-G8`, Zero Relaxation)

| Gate | Scope | Seeds (`n`) | Status | Key Result |
|---|---|---|---:|---|
| `U-G1_r1_unified_theta` | `R1` Fixation | `[17551..17560]` (`10`) | **PASS** | `mean_active_error = 0.4379 deg`, `final_radius = 0.1930 deg`, `10/10`, `max_rel_diff = 0.0` |
| `U-G2_r2_unified_theta` | `R2` Flash | `[17561..17570]` (`10`) | **PASS** | `t20 = [10.4..88.5] ms` strictly monotonic across all 9 hops, `10/10`, `max_rel_diff = 0.0` |
| `U-G3_r3_unified_theta` | `R3` Habituation | `[17571..17590]` (`20`) | **FAIL** | `7/9` gate keys `PASS` (`7/8` leaf sub-gates; `ER3-G4a` and parent `ER3-G4` `FAIL`), `0` aborts; **sole leaf miss `ER3-G4a_habituation_depth`** (`PFC h_drop_n_pos = 17/20` vs `>= 18/20`) |
| `U-G4_r4_unified_theta` | `R4` GLO | `[17591..17610]` (`20`) | **PASS** | `10/10` sub-gates, `0` aborts, `V1 LO = +1.2109 Hz`, `PFC GO = +2.7691 Hz`, `H×O = +1.6927 Hz`, `max_rel_diff = 0.0` |
| `U-G5_r5_unified_theta` | `R5` OGLO | `[17611..17630]` (`20`) | **PASS** | `10/10` sub-gates, `0` aborts, `NoStim p_temp = 0.00105`, `AO−NS = +4.2969 Hz`, `BO−NS = +5.7726 Hz`, `id_flip = +26.6146 Hz`, `max_rel_diff = 0.0` |
| `U-G6_r6_r7_r8_exact_carryover_sha256` | `R6 v2 / R7 v1 / R8 v1` | Sealed receipts | **PASS** | `3/3` exact SHA-256 verified, `θ*_Extra` matched, `passed == true` |
| `U-G7_single_trial_bacc` | Single-trial `thr = 0.0` | Sealed + `[17631..17650]` (`20`) | **PASS** | `no_iti_reset=True`: `DMS = 0.775` (`NoWM = 0.525`), `GDMS = 0.775` (`NoWM = 0.525`, `NoComp = 0.500`), `rho_d = 1.000`, `rho_dpx = 1.000` |
| `U-G8_multitrial_continuity` | 2-trial `GDMS` (`1400 ms` gap) | `[17631..17650]` (`20`) | **PASS** | Arm B clears `20/20` `AA` & `20/20` `AB` in gap, `0/80` false clears + `0.0` parity on `D180`/`CAC`/`CAD`, `t2_cos_A = 1.000`, `rescue_d_sep = +1.1361` (`p_sf = 1.91e-6`) |

## 3. Exact Analysis of Preserved Findings & Scientific Boundaries

### 3.1 `U-R3` Sole Gate Miss (`ER3-G4a_habituation_depth`, `PARTIAL_NEGATIVE`)
All 10 areas showed large, highly significant habituation depth (`h_drop_hz = 3.9583–6.0764 Hz`, all `> 2.0 Hz`, all `p_sf <= 4.58e-5`) and strong spontaneous recovery (`rec_hz = 3.7731–6.3310 Hz`, all `> 1.0 Hz`, all `p_sf <= 1.14e-5`), with `0` aborts and `ER3-G4b`/`ER3-G4c` passing `10/10` areas. However, the very top area (`PFC`) showed:
- `PFC h_drop_hz = +4.2130 Hz` (`SD = 2.9267`, `SE = 0.6544`, `CI95 = [+2.9303, +5.4956]`, `min = -3.125`, `max = +9.0278`, `p_sf = 4.5776e-5`)
- **`PFC h_drop_n_pos = 17 / 20`** (`85%`), **one seed short** of the unrelaxed `ER3-G4a` criterion `math.ceil(0.9 * 20) = 18 / 20`.
- `PFC rec_hz = +4.3403 Hz` (`SD = 2.8145`, `19/20`, `p_sf = 1.1444e-5`, `recovery_fraction = 1.0302`).

Per repository rules, `ER3-G4a` is preserved verbatim as `FAIL` (`U-G3 = false`), making `EXTRA_UNIFIED_V1` an honest `PARTIAL_NEGATIVE` (`7/8`). Because `PFC h_drop` already exhibits `d ≈ 1.44` (`p_sf = 4.58e-5`), this is a borderline finite-sample count miss at `n = 20` on the higher-gain controller (`mg = 0.24` vs `Extra R3 v3`'s `mg = 0.20`), not a collapse of habituation.

### 3.2 `U-R5` Non-Gating Expected-Silence Boundary (`AAAA_omit − AAA__std`)
Recorded verbatim from `U-R5` (`n = 20`):
- **`pfc_aaaa_omit_minus_aaa__std`:** `mean = +1.2066 Hz` (`SD = 3.0627`, `SE = 0.6848`, `CI95 = [-0.1357, +2.5489]`, `min = -3.9931`, `max = +6.0764`, `12/20` positive, **`p_sf = 0.0970`, NS**).
- `p_temp_om_mean`: `AAAA_omit = 0.5211 ± 0.0632 (SE)`, `AAA__std = 0.6883 ± 0.0648 (SE)`.

Consistent with `Large R5` and `Extra R5 v2`, the endogenous temporal resonator bank responds to sequence-final silence even when that silence is part of the regular `AAA_` standard pattern; specificity to violated expectations rather than regular termination remains an explicit scientific boundary.

### 3.3 `U-G7` & `U-G8` Oracle-Free Continuity Qualification
- **`U-G7` (`no_iti_reset=True`, `n = 20`):** Removing the `TrialState.ITI` reset preserves exact single-trial fixed-threshold (`thr = 0.0`) balanced accuracy (`DMS = 0.775`, `GDMS = 0.775`), chance ablations (`DMS NoWM = 0.525`, `GDMS NoWM = 0.525`, `GDMS NoComp = 0.500`), perfect graded monotonicity (`rho_d = 1.000`, `rho_dpx = 1.000`), and diagonal retention (`cos_ac = 0.9605`, `diag = +1.3886`). Sealed `R7 v1` (`0.775`, ablations `0.525 / 0.500`) and `R8 v1` (`0.8125`, ablations `0.475 / 0.4625`) independently satisfy the promoted gate.
- **`U-G8` (2-trial continuous back-to-back `GDMS`, `n = 20`, `gap = 1400 ms`):**
  - **Arm A (`raw_no_iti`):** `0` clears; Trial-1 `C` stays write-locked (`t2_cos_C = 0.9583`, `t2_cos_A = 0.2855`), collapsing Trial-2 comparator separation (`AB − AA d_diff = +0.1385 ± 0.0012 (SE)`). *(Notably, `armA_t2_single_trial_bacc = 0.775` remains above chance despite a 9.2× collapse in `d_diff` because small residual `d_diff` shifts still sit cleanly around `delta_px = 0`.)*
  - **Arm B (`obs_event_clear`):** `20/20` `AA` and `20/20` `AB` trials clear **exactly once** (evaluator window `[t1_end - 28, s2_on)`: `20/20`; observed `clear_steps` span `[259..314]`, i.e., `t1_end + 14` to `s2_on - 1`, strictly inside the literal gap `[245, 315)`). Trial-2 vector retention recovers to `t2_cos_A = 1.0000` (`t2_cos_C = 0.0000`), `AB − AA d_diff = +1.2746` (`p_sf = 1.91e-6`, `20/20`), `AB − AA delta_px = +0.0677` (`p_sf = 1.91e-6`, `20/20`), `t2_st_bacc = 0.800` (`TNR = 1.00`, `TPR = 0.60`), `rescue_cos_A = +0.7145` (`p_sf = 1.91e-6`), and `rescue_d_sep = +1.1361` (`p_sf = 1.91e-6`).
  - **Non-interference parity:** `0/20` false clears and **exact `0.0` absolute parity** on `D180_CC`, `D180_CD`, `CAC_dist`, and `CAD_dist`.
  - **Scope boundary:** Because `obs_event_clear` clears after `1000 ms` (`50` steps) without salient sensory input (`y_l2 < 0.40`) following a sustained comparison (`>= 0.40` for `2` steps), a distractor followed by a quiet gap `>= 1000 ms` before the test stimulus would trigger premature clearing (in `CAC_dist`/`CAD_dist`, post-distractor quiet is `640 ms`).

### 3.4 Sealed Carryover Verification & Provenance
| Receipt | SHA-256 Match | `θ*_Extra` & `passed` |
|---|---|---|
| `techtree_extra_r6_fourglo_v2.json` | `true` (`5a4302ea...f6bd6`) | `true` (`n = 60`, `6/6`) |
| `techtree_extra_r7_dms_v1.json` | `true` (`70b6c761...fd214`) | `true` (`n = 20`, `6/6`) |
| `techtree_extra_r8_gdms_v1.json` | `true` (`6f9413b5...56cc1`) | `true` (`n = 20`, `6/6`) |

## 4. Visualizations
- **Unified Atlas:** [`figures/extra_unified_v1_atlas.png`](figures/extra_unified_v1_atlas.png)
- **Continuity (`U-G8`):** [`figures/extra_unified_v1_continuity.png`](figures/extra_unified_v1_continuity.png)

## 5. Runtime & Interrupt Disclosure
Stages `r1–r4` ran against `84c064df` (`u_r1`: `52.6 s`, `u_r2`: `129.7 s`, `u_r3`: `597.2 s`, `u_r4`: `2024.2 s`). A server restart interrupted `u_r4` strictly after all `428` trials, `9/9` scientific gates, and `max_rel_diff = 0.0` had written to disk, during `V0–V3` figure generation; `finalize_ur4_viz.py` completed the exact `extra_r4_glo.py:1023-1070` figure step (`ER4-G6 = true`, `passed = true`) before resuming `r5,continuity,aggregate` (`u_r5`: `1419.0 s`, total resumed wall `2515.2 s`).

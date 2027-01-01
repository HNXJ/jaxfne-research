# Pre-Execution Specification: Tier 4 Extra Unified `θ*_Extra` Consolidation (`EXTRA_UNIFIED_V1`)

**Author:** HN  
**Status:** FROZEN PRIOR TO EXECUTION (`parent_commit = 30fd400a`, `32/32` complete)  
**Engine:** `jaxfne==0.5.20`, CPU (`dt = 0.1 ms`, `decay = "exp"`, `alpha = 0.02 1/ms` vs `0.0`)  
**Module:** `jomission/omission_techtree/extra_unified_theta.py`  
**Tests:** `tests/test_omission_techtree_extra_unified.py`  
**Firewall:** `empirical_omission_data_accessed = false` · zero `TrialState.ITI` oracle hooks in `U-G7`/`U-G8` · locked confirmatory seeds `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]` untouched.

## 1. Objective

Qualify **one single frozen parameter vector `θ*_Extra`** across all 8 rungs (`R1–R8`) on the 10-area `Extra` hierarchy (`V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `N = 450`, `7820` intra-column ephaptic pairs, `0` cross-area ephaptic edges), selected on already-spent diagnostic seeds `[17135..17138]` as the Pareto-dominant winner of the 5-config `(mg, kd)` screen and exact zero-shot carryover already used in sealed `Extra R6 v2`, `R7 v1`, and `R8 v1`:

| Parameter | Frozen Value | Provenance |
|---|---:|---|
| `kp_sens_pA` | `320.0` | `Extra R1 v2–R8 v1` |
| `motor_gain` | `0.24` | Pareto winner (`[17135..17138]`) & `R6 v2 / R7 v1 / R8 v1` |
| `kd_sens_pA` | `70.0` | Pareto winner (`[17135..17138]`) & `R6 v2 / R7 v1 / R8 v1` |
| `acq_margin_s` | `14.0` (`max_total_s = 30.6 s`) | `Extra R4 v4–R8 v1` |
| `r3.flash_pA` | `250.0` | `Extra R3 v3` |
| `r4.e_lag_steps` | `4` (`80 ms`) | `Extra R4 v4` |
| `r5` (`kappa_osc`, `om_lag`, `off`, `w_conc_thr`) | `0.85`, `2`, `4`, `0.10` | `Extra R5 v2` |
| `g_wm_pA`, `g_choice_pA` | `45.0`, `160.0` | Unmodified `DMS_V3_PARAMS` / `GDMSParams()` |
| `obs_event_clear` (`thr`, `dwell`, `quiet`) | `y_hi = 0.35`, `dwell_steps = 2`, `50` (`1000 ms`, `y_l2 < y_hi`) | Diagnostic pilot v2 (`[17135..17138]`, symmetric Schmitt parameters) |

## 2. Fresh Disjoint Seed Blocks (`[17551..17650]`, `n_total = 100`)

All seeds validated via `validate_techtree_seeds(seeds, tier="extra")` and strictly disjoint from all prior used/reserved seeds (`<= 17550`) and locked confirmatory seeds (`[17127..17134]`):

- `UNIFIED_R1_SEEDS_10`: `[17551..17560]` (`n = 10`)
- `UNIFIED_R2_SEEDS_10`: `[17561..17570]` (`n = 10`)
- `UNIFIED_R3_SEEDS_20`: `[17571..17590]` (`n = 20`)
- `UNIFIED_R4_SEEDS_20`: `[17591..17610]` (`n = 20`)
- `UNIFIED_R5_SEEDS_20`: `[17611..17630]` (`n = 20`)
- `UNIFIED_CONT_SEEDS_20`: `[17631..17650]` (`n = 20`)

## 3. Hard Gates (`U-G1..U-G8`, Zero Relaxation)

1. **`U-G1_r1_unified_theta`:** Unmodified `run_extra_r1_qualification` under `θ*_Extra` passes all original `ER1-G1..ER1-G6`.
2. **`U-G2_r2_unified_theta`:** Unmodified `run_extra_r2_qualification` under `θ*_Extra` passes all original `ER2-G1..ER2-G6`.
3. **`U-G3_r3_unified_theta`:** Unmodified `run_extra_r3_qualification` under `θ*_Extra` passes all original `ER3-G1..ER3-G6`.
4. **`U-G4_r4_unified_theta`:** Unmodified `run_extra_r4_qualification` (`e_lag_steps=4`, `ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS`) under `θ*_Extra` passes all original `ER4-G1..ER4-G6`.
5. **`U-G5_r5_unified_theta`:** Unmodified `run_extra_r5_qualification` under `θ*_Extra` passes all original `ER5-G1..ER5-G6`.
6. **`U-G6_r6_r7_r8_exact_carryover_sha256`:** Sealed receipts match exact SHA-256 hashes, `θ*_Extra`, and `passed == true`:
   - `works/fixation-oglo/data/techtree_extra_r6_fourglo_v2.json` (`5a4302ea...f6bd6`)
   - `works/fixation-oglo/data/techtree_extra_r7_dms_v1.json` (`70b6c761...fd214`)
   - `works/fixation-oglo/data/techtree_extra_r8_gdms_v1.json` (`6f9413b5...56cc1`)
7. **`U-G7_single_trial_bacc`:** Fixed-threshold (`thr = 0.0`) single-trial balanced accuracy promoted to hard gate:
   - Both sealed `R7 v1` and `R8 v1` `y_d100_delta_px.balanced_acc >= 0.70`, `NoWM` and `NoComp` `<= 0.60`.
   - Fresh `n = 20` `no_iti_reset=True` (zero `TrialState.ITI` oracle): `DMS st_bacc >= 0.70`, `GDMS st_bacc >= 0.70`, `DMS NoWM <= 0.60`, `GDMS NoWM <= 0.60`, `GDMS NoComp <= 0.60`, `GDMS Spearman rho_d >= 0.90 & rho_dpx >= 0.90`, `0` aborts, `all_finite`.
8. **`U-G8_multitrial_continuity`:** Continuous 2-trial back-to-back active-fixation `GDMS` (`Trial 1: C→D`, `1400 ms` active gap, `Trial 2: A→A` vs `A→B`, zero membrane reset, zero `TrialState.ITI` reset):
   - `0` aborts, `all_finite`.
   - Arm A (`raw_no_iti`): `0` clear events (demonstrates baseline write-lock proactive interference).
   - Arm B (`obs_event_clear`): `clear_events == 1` on `>= 19/20` `AA` trials AND `>= 19/20` `AB` trials; `clear_events == 0` and exact `0.0` parity vs `run_extra_gdms_trial` on `100%` (`20/20`) of `D=180` (`CC`, `CD`) and `CAC_dist`/`CAD_dist` single trials.
   - Arm B rescues Trial-2 `cos_ret(A) >= 0.90`, paired `AB > AA` `d_diff` (`p_sf < 0.001`), paired `AB > AA` `delta_px` (`p_sf < 0.01`, `st_bacc >= 0.70`), and beats Arm A (`Arm B − Arm A` `cos_ret(A) > 0` and `d_diff` separation `> 0`, both `p_sf < 0.001`).

## 4. Non-Gating Scientific Boundary Readouts

- **`R5` expected-silence specificity:** `pfc_aaaa_omit_minus_aaa__std` (`mean`, `sd`, `se`, `CI`, exact `p_sf`) plus `p_temp_om_mean` for `AAAA_omit` and `AAA__std` are reported verbatim from the `U-R5` receipt without altering `ER5-G1..ER5-G6`.
- **`obs_event_clear` scope limit:** The post-comparison silence-clearing FSM uses sustained comparison readout (`>= y_hi` for `dwell_steps=2`) followed by `1000 ms` (`50` steps) without salient sensory input (`y_l2 < y_hi`). In single-trial `CAC_dist`/`CAD_dist`, post-distractor quiet is `32` steps (`640 ms < 1000 ms`). A distractor followed by a quiet gap `>= 1000 ms` before the test stimulus would trigger clearing; generalizing to arbitrary long post-distractor gaps remains future work.

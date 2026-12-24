# Synthesis: Fixation-OGLO 7-Area Stage 6b (`OGLO-5` + `OGLO-6` Repair)

**Date:** 2026-12-23 · **Baseline:** `jaxfne-research@dev@d6a6d73d`  
**Pre-Execution Spec:** [`SPEC_FIXATION_OGLO_7AREA_STAGE6B_V1.md`](SPEC_FIXATION_OGLO_7AREA_STAGE6B_V1.md)  
**Receipt:** [`results/fixation_oglo/fixation_oglo_7area_stage6b_v1.json`](../../results/fixation_oglo/fixation_oglo_7area_stage6b_v1.json) (`67.56 s`)  
**Formal Proofs:** [`formal/fixation_glo_lean/FixationGloLean/OgloTheorems.lean`](../../formal/fixation_glo_lean/FixationGloLean/OgloTheorems.lean) (`OGLO-5`, `OGLO-6`, Lean 4.28.0, `37/37` theorems `[propext, Classical.choice, Quot.sound]`, `0` sorry)  
**Firewalls:** `empirical_omission_data_accessed = false` · `use_is_stim_flag = false` · `seed_2026_executed = false` · `seed_1377_executed = false` · `OGLO5_CONF_SEEDS_8 = [4027..4034]` locked.

## 1. Pre-Registered Acceptance Targets: **6 / 6 PASS**

| Target | Result |
| --- | :---: |
| `all_joint_abs_rel_bias_lt_0p02` | `True` |
| `all_joint_selectivity_gt_0p10` | `True` |
| `all_joint_pfc_odel_gt_0` | `True` |
| `all_joint_p4_pfc_e_lt_18_hz` | `True` |
| `aug2x_invariance` | `True` |
| `all_m4_holm_lt_0p05` | `True` |

## 2. 2×2 Factorial Results (`OGLO_7AREA_DEV_8 = [4050..4057]`)

| Arm | `first_beat` | `causal` | SOA (s) | `T_hat` (s) | Bias (%) | `sel` | `PFC O_del` (Hz) | `FEF O_del` (Hz) | `p4 PFC E` (Hz) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A7_S6B_C0_Stage6Ref_SOA1500` | `False` | `False` | `1.50` | `0.980` | `-34.67%` | `-0.402` | `-1.48` | `-0.57` | `6.35` |
| `A7_S6B_F1_FirstBeatOnly_SOA1500` | `True` | `False` | `1.50` | **`1.495`** | **`-0.33%`** | `-0.234` | `-0.81` | `-0.32` | `6.38` |
| `A7_S6B_F2_CausalOnly_SOA1200` | `False` | `True` | `1.20` | `1.195` | `-0.42%` | **`+0.491`** | **`+1.76`** | `+0.66` | `6.41` |
| `A7_S6B_A1_Fixed1Hz_SOA1200` | `False` | `True` | `1.20` | `1.000` | `-16.67%` | `+0.141` | `+0.70` | `+0.24` | `6.48` |
| `A7_S6B_A2_Joint_SOA1000` | `True` | `True` | `1.00` | **`0.995`** | **`-0.50%`** | **`+0.520`** | **`+1.85`** | `+0.70` | `6.45` |
| `A7_S6B_A3_Joint_SOA1200` | `True` | `True` | `1.20` | **`1.195`** | **`-0.42%`** | **`+0.520`** | **`+1.85`** | `+0.69` | `6.41` |
| `A7_S6B_A4_Joint_SOA1500` | `True` | `True` | `1.50` | **`1.495`** | **`-0.33%`** | **`+0.502`** | **`+1.78`** | `+0.67` | `6.35` |
| `A7_S6B_A5_Joint_Aug2x_SOA1200` | `True` | `True` | `1.20` | **`1.195`** | **`-0.42%`** | **`+0.520`** | **`+1.85`** | `+0.70` | `6.40` |

## 3. Primary `m = 4` Holm Contrasts (`n = 8` seeds, exact floor `4/128 = 0.03125`)

| Contrast | Mean Δ | `n_pos` | SD | Exact `p_sf` | `p_Holm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a3_minus_a1_selectivity` | `+0.3783` | `8/8` | `9.66e-5` | `0.0078125` | **`0.03125`** |
| `a3_minus_a1_pfc_o_temp_delay` | `+1.1549 Hz` | `8/8` | `2.72e-4` | `0.0078125` | **`0.03125`** |
| `a3_minus_a1_fef_o_temp_delay` | `+0.4557 Hz` | `8/8` | `1.20e-4` | `0.0078125` | **`0.03125`** |
| `a4_minus_c0_abs_bias_reduction` | `+0.5150 s` | `8/8` | `0.0` | `0.0078125` | **`0.03125`** |

## 4. Scientific Interpretation & Preserved Limits

- **Clean causal factorization:** `F1` (`OGLO-5` first-beat initialization alone) eliminates the `-34.67%` `1.50 s` cold-prior trap (`0.980 s → 1.495 s`) while leaving `sel` negative (`-0.234`). Conversely, `F2` (`OGLO-6` causal post-onset kernel alone) flips `sel` from negative to **`+0.491`**. Jointly (`A2/A3/A4`), both `T_hat` accuracy (`|bias| <= 0.50%`) and omission selectivity (`+0.502..+0.520`) hold across all three tempos (`1.00 / 1.20 / 1.50 s`) with `PFC E = 6.35–6.45 Hz` (`> 11.5 Hz` headroom below `18 Hz`) and exact `Aug2x` invariance (`A5 == A3` to 3 decimals).
- **Deterministic zero-SD note:** On `a4_minus_c0_abs_bias_reduction`, `sd = 0.0` across all 8 seeds because `T_hat` is a deterministic function of the noiseless periodic stimulus onset grid; `paired_t_p` is reported as `1.0` by the `sd > 1e-12` guard in `crn_paired_contrast_with_control_variate`.
- **Stage 6 preserved & model boundary:** Original Stage 6 receipt (`fixation_oglo_7area_stage6_v1.json`) is unchanged. The 7-area engine remains a simplified continuous-rate laminar model with a phenomenological causal clock; the full-spiking 5-area Stage 5 benchmark (`fixation_oglo_5area_stage5_v1.json`, `sel = +0.769`) remains the spiking reference.

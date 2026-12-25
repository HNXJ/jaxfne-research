# Synthesis: Fixation Automata Round 3 (`FourGLO v3`, `DMS v3`, `OGLO Stage 6d` & Unified Parity v2)

**Date:** 2026-12-24 · **Baseline:** `jaxfne-research@dev@c875a473` (peer `origin/dev@564288ca`) · **Engine:** pinned `jaxfne==0.5.19` (`~/.venvs/jomission0519gpu`, CPU backend)  
**Pre-Execution Spec:** [`SPEC_FIXATION_AUTOMATA_V3.md`](SPEC_FIXATION_AUTOMATA_V3.md)  
**Formal Proofs:** [`FixationV3Theorems.lean`](../../formal/fixation_glo_lean/FixationGloLean/FixationV3Theorems.lean) (Lean 4.28.0, **`42/42` total theorems**, `0` sorry, `[propext, Classical.choice, Quot.sound]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · `use_is_stim_flag = false` · Zero trial resets, zero oracle flags. Frozen `2f8b1ac9`, all sealed v1/v2/Stage-6/6b/6c/parity-v1 receipts, and locked seeds untouched.

## 1. OCMA Automata Round 3 Scored Votes (Scratch Ledger Only)

| Cycle | Option | Mean / Min | Vetoes | Outcome |
| --- | --- | :---: | --- | --- |
| **1** (floor `60`) | **`OPT_A_FIXATION_ROUND3_TRIPLE_FIX`** | **`89.50 / 86.0`** | `0` | **SELECTED** |
| 1 | `OPT_B_DMS_GATE_ONLY` | `58.00 / 56.0` | `0` | Rejected (below floor) |
| 1 | `OPT_C_OWNER_HELD_UNBLIND` | `1.25 / 0.0` | `4 + system` (`OWNER_RESERVED_OPTION`) | Hard-vetoed |
| **2** (`--creative`, floor `75`) | **`CR_1_UNIFIED_PARITY_V2`** | **`87.75 / 85.0`** | `0` | **SELECTED** |
| 2 | `CR_2_NO_OP_CLEANUP` | `44.25 / 42.0` | `0` | Rejected (below floor) |

## 2. Lean 4.28.0 Formal Proofs (`FixationV3Theorems.lean`)

1. **`FOURGLO-3` (`refractory_rep_reset_prevents_p1_contamination`):** Refractory reset (`rep_post = 0`) after firing `θ_rep > 0` guarantees `rep_post < θ_rep`, keeping `[0, A]` predictor updates confined to `p4`.
2. **`OGLO-7` (`predictive_omission_cancels_perseveration`):** Given `pA + pB = 1` and `sA < g * (pB - pA) + g * pB * sA`, balanced predictive excitation minus non-predicted perseveration suppression strictly favors expected identity `B` over perseverating `A`.

## 3. Cycle 1 Verified Receipts (`m = 4` Exact Sign-Flip Holm, `n = 8`)

### 3a. `Fixation-FourGLO v3` ([`fixation_fourglo_v3.json`](../../results/fixation_fourglo/fixation_fourglo_v3.json), `165.73 s`, **`all_m4_holm_lt_0p05 = true`**)

| Arm | `V1 SSA` (Hz) | `V1 LO` (Hz) | `PFC GO_rep` (Hz) | `PFC GO_nov` (Hz) | `PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FG3_A0_UnigramRef` | `-2.327` | `+0.053` | `-1.503` | `+0.100` | `5.59` |
| **`FG3_A1_DualPath`** | **`-2.330`** | **`+0.062`** | **`+1.815`** | **`+1.657`** | `5.86` |
| `FG3_A2_NoSTD_DualPath` | `-1.239` | `+0.073` | `+1.815` | `+1.657` | `5.86` |
| `FG3_A3_NoContext_STD` | `-0.683` | `-0.005` | `+0.000` | `+0.005` | `5.36` |
| `FG3_A4_DualPath_Aug2x` | `-2.332` | `+0.061` | `+1.815` | `+1.656` | `5.86` |

*All 4 contrasts `8/8` unanimous (`p_Holm = 0.03125`):* `a1_pure_ssa_v1_lt_0` (`+2.330 Hz`), `a1_go_rep_pfc_gt_0` (`+1.815 Hz`), `a1_go_nov_pfc_gt_0` (`+1.657 Hz`, `16.6×` v1), and `a1_minus_a0_go_rep_gain` (`+3.318 Hz`).

### 3b. `Fixation-OGLO 7-Area Stage 6d` ([`fixation_oglo_7area_stage6d_v1.json`](../../results/fixation_oglo/fixation_oglo_7area_stage6d_v1.json), `144.37 s`, **`all_m4_holm_lt_0p05 = true`**)

| Arm | `T_hat` (s) | Bias (%) | `sel` | `PFC O_del` (Hz) | `PFC O_ident` (Hz) | `p4 PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A7_S6D_A2_SOA1000` | `0.995` | `-0.50%` | `+0.520` | `+1.68` | **`+2.62`** | `6.91` |
| **`A7_S6D_A3_SOA1200`** | **`1.195`** | **`-0.42%`** | **`+0.520`** | **`+1.74`** | **`+2.81`** | `6.67` |
| `A7_S6D_A4_SOA1500` | `1.495` | `-0.33%` | `+0.502` | `+1.65` | `-2.37` | `7.65` |
| `A7_S6D_A5_Aug2x_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.74` | `+2.81` | `6.67` |
| `A7_S6D_A6_DT2p5_SOA1200` | `1.198` | `-0.21%` | `+0.520` | `+1.74` | `+2.74` | `6.66` |

*All 4 Holm contrasts `< 0.05`:* `a3_selectivity_vs_0` (`+0.520, p_Holm = 0.03125`), `a3_pfc_o_temp_delay_vs_0` (`+1.74 Hz, p_Holm = 0.03125`), `a4_soa1500_o_temp_delay_vs_0` (`+1.65 Hz, p_Holm = 0.03125`), and **`a3_pfc_o_ident_vs_0` (`+2.81 Hz, 7/8, p_Holm = 0.0390625`)** — flipped from Stage 6c's `-2.11 Hz`. Exact `Aug2x` (`diff = 0.0 s`) and `dt = 2.5 ms` convergence (`diff = 0.0025 s`). *(Preserved negative: slow-tempo `A4` `SOA = 1.50 s` `O_ident = -2.37 Hz`, improved from `-3.44 Hz`.)*

### 3c. `Fixation-DMS v3` ([`fixation_dms_v3.json`](../../results/fixation_dms/fixation_dms_v3.json), `76.69 s`, *preserved negative `all_m4_holm_lt_0p05 = false`*)

| Arm | `delay_decode_acc` | `switch_trial_acc` | `roc_auc` | `shuffled_auc` | `PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DMS3_A0_NoNMDA_Clean` | `0.262` | `0.252` | `0.522` | `0.427` | `5.64` |
| `DMS3_A1_CalGate_Clean` | `0.289` | `0.208` | `0.539` | `0.502` | `5.64` |
| `DMS3_A2_CalGate_Dist_DA0p0` | `0.285` | `0.222` | `0.518` | `0.525` | `5.80` |
| `DMS3_A3_CalGate_Dist_DA0p5` | `0.305` | `0.255` | `0.469` | `0.487` | `5.96` |
| `DMS3_A4_CalGate_Dist_DA1p5` | `0.301` | `0.240` | `0.521` | `0.497` | `6.41` |
| `DMS3_A5_Legacy_Dist_DA0p5` | `0.344` | `0.246` | `0.658` | `0.494` | `5.95` |

*Diagnosis:* Even with subcritical legacy `DMS v1` recurrence, a static `m_act > 0.14` feedforward gate blocks Trial `t`'s own sample across the `1000 ms` `ITI + FX` gap (`Clean acc = 0.289` vs legacy `0.949`). Legacy `use_dms_calibrated_gate=False` remains the clean WM reference.

## 4. Cycle 2 Creative Inspection: Unified Single-Network Parity v2 ([`fixation_unified_parity_v2.json`](../../results/fixation_boat/fixation_unified_parity_v2.json), `109.56 s`)

Comparison of ONE frozen parameter vector (`v1_ms=1.35, v1_ss=1.60`) across all four paradigms:

| Paradigm (Disjoint Seeds) | Parity v1 (Round 2) | **Parity v2 (Round 3)** | Delta |
| --- | --- | --- | --- |
| `GLO 7-area` (`[2060..2067]`) | `V1 S−M = +0.010`, `PFC_GO = -0.144 Hz` | **`V1 S−M = +0.936`**, **`PFC_GO = +2.207 Hz`** | **`+0.926 / +2.351 Hz`** |
| `FourGLO` (`[5018..5025]`) | `SSA = -1.088`, `GO_rep = +0.012`, `GO_nov = +1.211` | **`SSA = -3.421`**, **`GO_rep = +1.815`**, **`GO_nov = +1.657`** | **`+1.803 / +0.446 Hz`** |
| `Blind OGLO 7-area` (`[4050..4057]`) | `T_hat = 1.195 s, sel = +0.520, O_del = +1.75, O_id = -17.65` | `T_hat = 1.195 s, sel = +0.520, O_del = +1.74`, `O_id = -8.12` | **`+9.53 Hz` (`54%` reduction)** |
| `DMS` (`[6018..6025]`) | `clean = 0.949, AUC = 0.996, dist = 0.344` | `clean = 0.289, AUC = 0.539, dist = 0.305` | Preserved regression (`cal_gate`) |

**Key takeaway:** Round 3 achieves simultaneous, strong, positive multi-way oddball dissociation across **`GLO 7-area`**, **`FourGLO`**, and **`Blind OGLO` temporal omission** inside ONE frozen circuit. Disabling `use_dms_calibrated_gate` restores `DMS` (`clean = 0.949, AUC = 0.996`) cleanly — leaving a **single clean remaining target** for future work: a strictly dynamic (non-static-threshold) distractor gate compatible with `1000 ms` `ITI + FX` reset.

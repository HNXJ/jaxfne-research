# Synthesis: Fixation Automata Round 2 (`FourGLO v2`, `DMS v2`, `OGLO Stage 6c` & Unified Parity)

**Date:** 2026-12-24 · **Baseline:** `jaxfne-research@dev@c9bec250` (peer `origin/dev@8c9e8678`) · **Engine:** pinned `jaxfne==0.5.19` (`~/.venvs/jomission0519gpu`)  
**Pre-Execution Spec:** [`SPEC_FIXATION_AUTOMATA_V2.md`](SPEC_FIXATION_AUTOMATA_V2.md)  
**Formal Proofs:** [`FixationV2Theorems.lean`](../../formal/fixation_glo_lean/FixationGloLean/FixationV2Theorems.lean) (Lean 4.28.0, **`40/40` total theorems**, `0` sorry, `[propext, Classical.choice, Quot.sound]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · `use_is_stim_flag = false` · Zero trial resets, zero oracle flags. Frozen `paper/jomission_fixation_glo_v2_wx/*` (`2f8b1ac9`), sealed v1/Stage-6/Stage-6b receipts, and locked seeds (`1377`, `2018..2042`, `2050..2057`, `3018..3034`, `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`) untouched.

## 1. `jaxfne 0.5.19` Zero-Exposure Audit

Audited the three `0.5.18` silent bugs fixed in `jaxfne==0.5.19` (`wheel_sha256: 8f5a368d...`, [`results/jaxfne_0519_migration.json`](../../results/jaxfne_0519_migration.json)):
- `simulate_edge_recurrent_izhikevich_homeostatic`: **0** call sites repo-wide.
- `pkpd_modulation` HDP rule: **0** call sites repo-wide.
- `cross_to_self_power_ratio`: **0** call sites repo-wide (newly exported from `jaxfne.analysis`).
- Existing `HDPRule` registrations (`activity_balance*.py`, `adex_hdp.py`, `emergence_adex.py`) target `drive_bias` or the AdEx route, not Izhikevich edge-list weight polarity. **Zero exposure** across Fixation, District 5, Propofol v8, and SCZ.

## 2. OCMA Automata Scored Votes (Scratch Ledger Only)

| Cycle | Option | Mean / Min | Vetoes | Outcome |
| --- | --- | :---: | --- | --- |
| **1** (floor `60`) | **`OPT_A_UNIFIED_FIXATION_V2`** | **`88.25 / 84.0`** | `0` | **SELECTED** |
| 1 | `OPT_B_DMS_ONLY` | `58.50 / 55.0` | `0` | Rejected (below floor) |
| 1 | `OPT_C_TOUCH_FROZEN_OR_LOCKED` | `3.75 / 0.0` | `4 + system` (`OWNER_RESERVED_OPTION`) | Hard-vetoed |
| **2** (`--creative`, floor `75`) | **`CR_1_UNIFIED_SINGLE_NETWORK_PARITY`** | **`83.75 / 81.0`** | `0` | **SELECTED** |
| 2 | `CR_2_DOC_POLISH_ONLY` | `49.75 / 48.0` | `0` | Rejected (below floor) |

## 3. Lean 4.28.0 Formal Proofs (`FixationV2Theorems.lean`)

1. **`FOURGLO-1` (`unigram_cannot_flip_go_rep`):** Under adapted unigram context PE, `dA <= dB` and `pB <= pA` imply `max 0 (dA - c*pA) <= max 0 (dB - c*pB)`.
2. **`FOURGLO-2` (`transition_predictor_separates_go_rep_and_nov`):** Under a causal transition predictor with `pA < pB` and `pC < pB`, both `1 - pB < 1 - pA` and `1 - pB < 1 - pC` hold even when `dA < dB`.
3. **`DMS-1` (`timescale_gap_enables_distractor_gate_and_iti_reset`):** For `k > 0` and `t_d1 < t_iti`, `exp(-k * t_iti) < exp(-k * t_d1)`, bracketing any threshold `theta` between them for `Delay1` gating and `ITI + FX` reset.

## 4. Cycle 1 Verified Receipts (Preserving All Negatives Verbatim)

### 4a. `Fixation-FourGLO v2` ([`fixation_fourglo_v2.json`](../../results/fixation_fourglo/fixation_fourglo_v2.json), `107.74 s`, `FOURGLO_DEV_SEEDS_8 = [5018..5025]`)

| Arm | `V1 SSA` (Hz) | `V1 LO` (Hz) | `PFC GO_rep` (Hz) | `PFC GO_nov` (Hz) | `PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FG2_A0_UnigramRef` | `-2.327` | `+0.053` | `-1.503` | `+0.100` | `5.59` |
| **`FG2_A1_TransitionPred`** | **`-0.679`** | `-0.001` | **`+0.012`** | **`+1.211`** | `6.01` |
| `FG2_A2_NoSTD_TransitionPred` | `+0.011` | `+0.006` | `+0.012` | `+1.211` | `6.01` |
| `FG2_A3_NoContext_STD` | `-0.683` | `-0.005` | `+0.000` | `+0.005` | `5.36` |
| `FG2_A4_TransitionPred_Aug2x` | `-0.681` | `-0.002` | `+0.012` | `+1.209` | `6.01` |

*Key advance & preserved negative:* Switching from unigram PE to the causal online transition predictor **flipped `GO_rep` from `-1.503 Hz` to `+0.012 Hz`**, boosted **`GO_nov` `12×` (`+0.100 → +1.211 Hz`)**, retained clean `V1 SSA = -0.679 Hz` (abolished to `+0.011 Hz` in `NoSTD` control), and preserved `Aug2x` invariance (`PFC = 6.01 Hz`, `GO_nov = +1.209 Hz`). `all_m4_holm_lt_0p05 = false` is preserved verbatim because `GO_rep = +0.012 Hz` sits near zero.

### 4b. `Fixation-DMS v2` ([`fixation_dms_v2.json`](../../results/fixation_dms/fixation_dms_v2.json), `52.20 s`, `DMS_DEV_SEEDS_8 = [6018..6025]`)

| Arm | `delay_decode_acc` | `switch_trial_acc` | `roc_auc` | `shuffled_auc` | `PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DMS2_A0_NoNMDA_Clean` | `0.242` | `0.236` | `0.529` | `0.429` | `5.64` |
| `DMS2_A1_WMGate_Clean` | `0.293` | `0.234` | `0.553` | `0.500` | `5.64` |
| `DMS2_A2_WMGate_Distractor_DA0p0` | `0.293` | `0.251` | `0.524` | `0.486` | `5.80` |
| `DMS2_A3_WMGate_Distractor_DA0p5` | `0.293` | `0.255` | `0.581` | `0.478` | `5.96` |
| `DMS2_A4_WMGate_Distractor_DA1p5` | `0.316` | `0.255` | `0.578` | `0.500` | `6.41` |
| `DMS2_A5_LegacyNoGate_Distractor_DA0p5` | `0.344` | `0.246` | `0.658` | `0.494` | `5.95` |

*Preserved negative (diagnostic hysteresis lock-in):* `all_m4_holm_lt_0p05 = false`. The elevated `rec_wm_hier` (`0.55 + 0.95 = 1.50` vs legacy `0.72`) kept `s_nmda > 0.18` across the `1000 ms` `ITI + FX` gap, causing `gate_ff_raw` to block Trial `t`'s own sample — directly exhibiting the lower-threshold failure mode bounded by Lean theorem `DMS-1`. Legacy `DMS` (`use_wm_hierarchy_gate=False`) remains the high-accuracy reference (`Clean acc = 0.949, AUC = 0.996`).

### 4c. `Fixation-OGLO 7-Area Stage 6c` ([`fixation_oglo_7area_stage6c_v1.json`](../../results/fixation_oglo/fixation_oglo_7area_stage6c_v1.json), `71.33 s`, `OGLO_7AREA_DEV_8 = [4050..4057]`)

| Arm | `T_hat` (s) | Bias (%) | `sel` | `PFC O_del` (Hz) | `PFC O_ident` (Hz) | `p4 PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A7_S6C_A2_SOA1000` | `0.995` | `-0.50%` | `+0.520` | `+1.69` | `-2.42` | `6.73` |
| `A7_S6C_A3_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.75` | `-2.11` | `6.56` |
| `A7_S6C_A4_SOA1500` | `1.495` | `-0.33%` | `+0.502` | `+1.65` | `-3.44` | `7.63` |
| `A7_S6C_A5_Aug2x_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.75` | `-2.13` | `6.56` |
| `A7_S6C_A6_DT2p5_SOA1200` | `1.198` | `-0.21%` | `+0.520` | `+1.75` | `-2.20` | `6.55` |

*Convergence & preserved negative:* Exact `Aug2x` invariance (`aug2x_t_hat_diff_s = 0.0`), strong `dt = 2.5 ms` convergence (`dt_conv_t_hat_diff_s = 0.0025 s`, `dt_conv_sel_diff = 0.00075`), and `all_m4_holm_lt_0p05 = True` (`p_Holm = 0.03125` on all 4 contrasts). **Preserved negative:** `pfc_o_ident = -2.11 Hz` (`n_pos = 1/8, p_sf = 0.0234`, two-sided sign-flip): NMDA perseveration of the `p3` stimulus trace (`A` in `AAAX`) outweighs `pred_p_live` expectation (`B`) inside `p4`.

## 5. Cycle 2 Creative Inspection: Unified Single-Network Parity ([`fixation_unified_parity_v1.json`](../../results/fixation_boat/fixation_unified_parity_v1.json), `70.22 s`)

ONE frozen `Hierarchy7Config` (`v1_ms=1.35, v1_ss=1.60, STD+NMDA+STF+ContextPE+TransitionPred, use_wm_hierarchy_gate=False`) evaluated across all four Fixation paradigms with zero task-specific parameter tuning:

| Paradigm (Disjoint Seeds) | Key Metrics | Unified Verdict |
| --- | --- | --- |
| `GLO 7-area` (`[2060..2067]`) | `V1 S−M = +0.010 Hz`, `PFC_GO = -0.144 Hz`, `PFC E = 5.91 Hz` | Cross-task interference: decoupling `pe_eff` flattens `V1 S−M` vs `GLO7_C1` (`+0.942 Hz`) |
| `FourGLO` (`[5018..5025]`) | `SSA = -1.088 Hz`, **`GO_rep = +0.012 Hz`**, **`GO_nov = +1.211 Hz`** | Strongest multi-way oddball dissociation |
| `DMS` (`[6018..6025]`) | **`clean_acc = 0.949, AUC = 0.996`**, `dist_acc = 0.344, AUC = 0.658` | Full clean WM preserved; distractor resistance still limited |
| `Blind OGLO 7-area` (`[4050..4057]`) | **`T_hat = 1.195 s, sel = +0.520, O_del = +1.75 Hz`**, `O_id = -17.65 Hz` | Temporal omission preserved; higher `v1_ms/v1_ss` amplifies `p3` perseveration in `O_id` |

## 6. Next Scientific Horizon (Round 3 Candidates)

1. **`DMS-1` hysteresis calibration:** Lower `rec_wm_hier` / raise `gate_ff_raw` threshold strictly into the `exp(-k * t_iti) < θ < exp(-k * t_d1)` band proved by Lean 4 `DMS-1`.
2. **Perseveration-subtracted `O_ident` readout:** Separate lingering `p3` sensory trace (`s_nmda`) from anticipatory `pred_p_live` expectation during `p4` omission in 7-area OGLO.
3. **Dual-pathway `pe_eff` routing:** Retain local unigram `pe_total` in `V1` (`GLO S−M > 0`) while routing `TransitionPred` `gpe_trace` to `FEF/PFC` (`FourGLO GO_rep/GO_nov > 0`) to remove the unified-network trade-off exposed in Cycle 2.

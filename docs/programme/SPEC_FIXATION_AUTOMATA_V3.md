# Fixation Automata Round 3 — Pre-Execution Spec (`v3`)

**Status:** `SEALED_PRE_EXECUTION` (OCMA Automata Round 3, Cycle 1 vote in scratch ledger).  
**Date:** 2026-12-24 · **Baseline:** `jaxfne-research@dev@c875a473` (peer `origin/dev@564288ca`) · **Engine:** pinned `jaxfne==0.5.19` (`~/.venvs/jomission0519gpu`)  
**Firewalls:** `empirical_omission_data_accessed = false` · `use_is_stim_flag = false` · Zero trial resets, zero oracle flags. Frozen `2f8b1ac9`, all sealed v1/v2/Stage-6/6b/6c/parity-v1 receipts, and locked seeds untouched.

## 1. Formal Theorems (`formal/fixation_glo_lean/FixationGloLean/FixationV3Theorems.lean`)

1. **`FOURGLO-3` (`refractory_rep_reset_prevents_p1_contamination`):** Refractory reset of `rep_acc` to `0` after firing `θ_rep > 0` keeps post-reset contamination strictly below threshold (`0 < θ_rep`).
2. **`OGLO-7` (`predictive_omission_cancels_perseveration`):** For lingering perseveration `sA ≥ 0`, `pA + pB = 1`, and `sA < g * (pB - pA) + g * pB * sA`, balanced excitation/suppression favors expected identity `B` over perseverating `A`.

## 2. Backward-Compatible Shared Engine Upgrades (All Default `False`)

1. **`use_dual_pathway_pe: bool = False`:** Refractory reset of `rep_acc` after `is_high_rep` fires, plus dual-pathway PE routing (local `pe_total` preserved in `V1`, global `TransitionPred` `gpe_trace` routed by `h_k` to `FEF/PFC`).
2. **`use_dms_calibrated_gate: bool = False`:** Subcritical legacy `DMS v1` recurrence (`0.72 * g_nm_k * s_nmda`, `tau_nmda = 480 ms`) guaranteeing clean `ITI + FX` reset, plus prefrontal-weighted DA D1/D2 (`g_nm_k`, `g_ga_k`) and calibrated dendritic distractor gate `d2_gate / (1 + h_k * 18 * g_ga_k * max(0, m_act - 0.14))`.
3. **`use_omit_persev_cancel: bool = False`:** Balanced predictive excitation minus non-predicted perseveration suppression at `PFC` during blind omission (`gate_omit > 0`).

## 3. Pre-Registered Round 3 Benchmarks (`m = 4` Exact Sign-Flip Holm, `n = 8` Seeds)

1. **`Fixation-FourGLO v3`** (`FOURGLO_DEV_SEEDS_8 = [5018..5025]`): `FG3_A0_UnigramRef`, `FG3_A1_DualPath`, `FG3_A2_NoSTD_DualPath`, `FG3_A3_NoContext_STD`, `FG3_A4_DualPath_Aug2x`.
2. **`Fixation-DMS v3`** (`DMS_DEV_SEEDS_8 = [6018..6025]`): `DMS3_A0_NoNMDA_Clean`, `DMS3_A1_CalGate_Clean`, `DMS3_A2_CalGate_Dist_DA0p0`, `DMS3_A3_CalGate_Dist_DA0p5`, `DMS3_A4_CalGate_Dist_DA1p5`, `DMS3_A5_Legacy_Dist_DA0p5`.
3. **`Fixation-OGLO 7-Area Stage 6d`** (`OGLO_7AREA_DEV_8 = [4050..4057]`): `SOA = 1.00 / 1.20 / 1.50 s`, `Aug2x`, `dt = 2.5 ms` with `use_omit_persev_cancel=True`.

All negative, null, or trade-off outcomes will be preserved verbatim without retuning.

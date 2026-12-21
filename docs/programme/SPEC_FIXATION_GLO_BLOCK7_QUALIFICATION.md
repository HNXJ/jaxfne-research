# SPEC: Fixation-GLO Block 7 — Complete Developmental Mechanism Qualification

- **Status:** SEALED PRE-EXECUTION
- **Parent Baseline:** `HNXJ/jaxfne-research@dev` (`b8629c445fc20ab2842bc2c2bdb677064ab0919a`, Block 6 replication)
- **Parent Matrix:** `docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md` (`cbf72fcb`)
- **Seeds:** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` ONLY (`seed 2026` permanently retired; fresh confirmation owner-held)
- **Omission Firewall:** STRICTLY LOCKED (`zero_omissions_verified = True`; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`)
- **No Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control protocol matching `PMC11741236 Fig. 1b`.

---

## 1. Objectives (Block 7 Items 1–7)

1. **2×2 `(DualSign PE × V1 Laminar)` evaluation on `DEV_SEEDS_8` (Part 1):**
   - `B5_B_Cascade_Only` (minimal comparator; verify exact parity with Block 6 `M_Block6_Intact`)
   - `B5_C_Cascade_DualSign_PE` (`use_dual_sign_pe = True`, base `V1`)
   - `B5_B_V1Laminar_Only` (`use_dual_sign_pe = False`, `ff14_scale=2.4, v1_ms_scale=1.40, v1_ei_scale=1.75, ext_v1_m_gain=0.036`)
   - `B5_D_Cascade_DualSign_V1Laminar` (`use_dual_sign_pe = True`, V1 laminar/PV/SST balance)
   - Determine independently whether DualSign PE and V1 laminar E/I adjustments improve `P3`, `P6`, `P7`, `P8`, `P9` without degrading `P1`, `P2`, `P4`, `P5`.
2. **Absolute `P3/P4` & subthreshold-to-spike transduction audit (Part 1):**
   - Measure `ΔP4 = P4_main − P4_ctrl`, `ΔP3 = P3_main − P3_ctrl`, `ΔdP = ΔP4 − ΔP3`, and `ΔP4 / ΔdP` on `r_v4_norm`, `pred_ab`, `err_pos`, `err_neg`, `err_pfc`, `ga/gpv/gsst/V_m` (PFC targeted vs untargeted), and firing rates (`PFC_tgt, PFC_unt, PFC_E, PFC_PV, PFC_SST, V4_E, V1_E`).
   - Falsify any baseline-subtraction artifact: genuine GO generation requires positive `ΔP4` driving `PFC` targeted spikes, not solely negative `ΔP3`.
3. **Repaired `P1..P4` conductance-matched `No-STD` intervention (Part 2):**
   - Use the validated Block 4 matching procedure: average active-channel `x_std, x_ms` across **all 4 stimulus slots (`P1, P2, P3, P4`)** from Part 1's `B5_B_Cascade_Only` (NOT `P4`-only, fixing Block 6's ~3× rate confound).
4. **2×2 `(STD × Context)` factorial dissociation (Part 2):**
   - Cells: `B5_B_Cascade_Only` (`STD+, Ctx+`), `Static_W_pred` (`STD+, Ctx−`, Block 6), `B5_B_NoSTD_P1P4Matched` (`STD−, Ctx+`), `B5_B_NoSTD_P1P4Matched_StaticW` (`STD−, Ctx−`).
   - Report main effects, interaction, 95% CIs, and explicit physiological operating-point rates across all 4 cells.
5. **Direct paired feedback-ablation contrasts (Part 2):**
   - Compute `Intact − Ablate_PFC_to_V4_FB` and `Intact − Ablate_V4_to_V1_FB` directly across `DEV_SEEDS_8` on **both** `B5_B` (reusing Block 6 `b8629c44`) and `B5_C` (new Part 2 runs), rather than comparing separate significance classifications.
6. **Analytical temporal cascade characterization:**
   - Upgrade `glo_cascade.py` with the smooth exact `tau2 == tau1` limit (`phi(delta)` with Taylor expansion near `delta = 0`) and `cascade_impulse_peak_time_s`.
   - Sweep `tau2/tau1`, `SOA`, `ITI`, and `tau_scale` vs the 1-stage saturating `z_slow` trace in `results/fixation_boat/fixation_glo_block7_cascade_analysis_v1.json`.

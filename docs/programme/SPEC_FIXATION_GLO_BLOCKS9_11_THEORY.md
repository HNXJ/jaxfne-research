# SPEC: Fixation-GLO Blocks 9–11 — Mechanistic Interaction, Predictive Surfaces & Biophysical Identifiability

- **Status:** SEALED PRE-EXECUTION
- **Parent Baseline:** `HNXJ/jaxfne-research@dev@0996603c` (confirmed `B8_A_GainMatched_DualSign` reference architecture)
- **Immutable Confirmed Artifacts (DO NOT MODIFY):** `results/fixation_boat/fixation_glo_prospective_confirm_v1.json`, `docs/programme/SPEC_FIXATION_GLO_PROSPECTIVE_CONFIRM_V1.md`, `scripts/run_fixation_glo_prospective_confirm_v1.py`.
- **Development Seeds (ONLY):** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]`. Both `seed 2026` and `CONF_SEEDS_8 = [2027..2034]` are **permanently retired** and never executed or tuned against.
- **Omission Firewall:** STRICTLY LOCKED (`zero_omissions_verified = True`, zero `STIMULUS_OMITTED` / `'X'` tokens, `Fixation-OGLO` locked).
- **Zero Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control.

---

## Block 9 — Causal Mediation of the Antagonistic `STD × Context` Interaction

On `CONF_SEEDS_8`, removing dynamic STD at matched `P1..P4` mean conductance (`x_std = 0.7517, x_ms = 0.4361`) more than doubled `PFC GO` (`+1.64 → +3.52 Hz`) and produced a negative `STD × Context` interaction (`−2.053 Hz, p_sf = 0.0078`). To distinguish **direct attenuation of contextual cascade drive (`H9-1`: Natural Indirect Effect)** from **operating-point / shunting shift in the circuit (`H9-2`: Controlled Direct Effect)**, Block 9 executes a **2×2 step-matched drive-clamp mediation cross-design** at `2 ms` resolution on `DEV_SEEDS_8`:

| Cell | Host Circuit Operating Point | Replayed Contextual Cascade Drive `(r_v4_norm, gate_sc)` |
|---|---|---|
| `C_STD_Drive_STD` | Dynamic `STD+` | Live `STD+` (= intact `B8_A`) |
| `C_NoSTD_Drive_NoSTD` | Frozen `STD−` (`P1..P4` matched) | Live `STD−` (= `NoSTD_P1P4Matched`) |
| `C_STD_Drive_NoSTD` | Dynamic `STD+` | Exact step-matched replay of `STD−` |
| `C_NoSTD_Drive_STD` | Frozen `STD−` (`P1..P4` matched) | Exact step-matched replay of `STD+` |

Decomposition (exact seed-level `paired_contrast`, 95% CIs, `d_z`, two-sided `p_sf`):
- `Total = C_STD_Drive_STD − C_NoSTD_Drive_NoSTD`
- `Indirect_at_STD = C_STD_Drive_STD − C_STD_Drive_NoSTD` (mediation via cascade drive attenuation)
- `Indirect_at_NoSTD = C_NoSTD_Drive_STD − C_NoSTD_Drive_NoSTD` (reverse-swap mediation)
- `Direct_at_STD_Drive = C_STD_Drive_STD − C_NoSTD_Drive_STD` (circuit operating-point effect)
- `Direct_at_NoSTD_Drive = C_STD_Drive_NoSTD − C_NoSTD_Drive_NoSTD`
- Plus stage-by-stage `P1..P4` audit (`r_v4_norm`, `z1, z2`, `cos(h_P3, h_P4)`, `pred_ab`, `err_pos/neg`, `err_pfc_tgt`, `ga/gpv/gsst/g_tot/V_m`, `sp_tgt/sp_allE`) and a **3-equation closed-form minimal model** (`STD envelope → 2-stage linear cascade → RBF cosine-overlap dual-sign PE`).

---

## Block 10 — Novel Predictive Experiments & Dimensionless Scaling

- **Part 10A (Analytical / Reduced 5D Surfaces, pure NumPy):** Sweep `SOA ∈ [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0] s`, `ITI ∈ [0.5, 1.0, 2.0, 4.0, 6.0, 10.0] s`, `N_rep ∈ [2, 3, 4, 5, 6, 8]`, `tau_STD ∈ [0.15, 0.25, 0.40, 0.65, 1.0, 1.5, 2.5] s`, and `tau_ctx_scale ∈ [0.4, 0.7, 1.0, 1.5, 2.5]`. Test dimensionless scaling collapse on $\Pi_{\mathrm{LO}} = \mathrm{SOA}/\tau_{\mathrm{STD}}$, $\Pi_{\mathrm{GO}} = \mathrm{SOA}/t_{\mathrm{peak}}$, and $\Pi_{\mathrm{ITI}} = \mathrm{ITI}/t_{\mathrm{peak}}$ ($R^2_{\mathrm{collapse}}$ and max residual). Generate quantitative predictions across 4 rival hypotheses (`STD+Cascade2`, `STD+Cascade1`, `STD+SlotClock`, `PureSTD_NoContext`).
- **Part 10B (Full-288 Spiking Verification, `DEV_SEEDS_8`):** 9 conditions (`Nominal`, `P_A_FastSOA`, `P_A_SlowSOA`, `P_B_Rep3`, `P_B_Rep6`, `P_C_ShortITI`, `P_C_LongITI`, `P_D_FastSTD`, `P_D_SlowSTD`) testing:
  - **P-A:** Non-monotonic SOA bandpass for `PFC GO` vs monotonic decay for `V1 LO`.
  - **P-B:** Repetition-count turnover (`N_rep ∈ {3, 4, 6}`).
  - **P-C:** `ITI` carryover contrast (`0.5 s` vs `2.0 s` vs `6.0 s`).
  - **P-D:** Paradoxical opposite-sign `tau_STD` perturbation (`FastSTD = 0.25 s` vs `SlowSTD = 1.50 s`: slower STD raises `V1 LO` while suppressing `PFC GO`!).

---

## Block 11 — Biophysical Identifiability (JaxFNE Substrate, FIM, Profile-Loss & OED)

Using `jaxfne==0.5.17` / JAX `float64` exact forward-mode autodiff (`jax.jacfwd`):
- 4 rival differentiable model families sharing observables `(V1_LO, V4_LO, PFC_GO, dP3_err, dP4_err)` across the 9 Block 10 conditions: `M1_STD_Cascade2`, `M2_STD_Cascade1`, `M3_SFA_Cascade2`, `M4_STD_SlotClock`.
- Exact Fisher Information Matrix (`FIM = J^T Σ^{-1} J`), rank, condition number `κ`, and D-optimality `log det(FIM + εI)` under `D0_NominalOnly`, `D1_Nominal_Plus_SOA`, `D2_Nominal_SOA_ITI_Rep`, and greedy D-optimal 4-condition design `D3_Greedy_DOptimal_4Cond`.
- Exact profile-loss curves for all 6 parameters of `M1_STD_Cascade2` (`u_STD, tau_STD, tau_1, tau_2_over_tau_1, sigma, g_err`) under `D0` vs `D3`.
- 4×4 cross-family model-identifiability confusion matrix under `D0` vs `D3`.

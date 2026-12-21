# SPEC: Fixation-GLO Block 5 — Targeted Mechanistic Repair

- **Status:** SEALED PRE-EXECUTION
- **Parent Baseline:** `HNXJ/jaxfne-research@dev` (`762e1be5c65a663b48811ccb49fe1de7076fd58b`, Block 4 localization)
- **Parent Matrix:** `docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md` (`cbf72fcb`)
- **Seeds (Screen):** `DEV_SEEDS_4 = [2018, 2019, 2020, 2021]` ONLY (`seed 2026` permanently retired; fresh confirmation owner-held)
- **Omission Firewall:** STRICTLY LOCKED (`zero_omissions_verified = True`; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`)
- **No Shortcuts:** `use_is_stim_flag = False`, zero trial resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control protocol matching `PMC11741236 Fig. 1b`.

---

## 1. Evidence-Grounded Root Causes from Block 4 (`762e1be5`)

Block 4 localized why `M_Mech_288_Intact` failed `P5` (`PFC GO = -0.11 Hz ns`) and `P3` (`V1 LO: M +2.74 > S +2.10 Hz`):

| Cause | Block 4 Observation (`results/fixation_boat/fixation_glo_block4_localization_v1.json`) | Minimal Biophysical Repair |
|---|---|---|
| **A. Ordinal trace saturation** | Single-stage saturating `z_slow` (`TAU_SLOW=2.2..3.2 s`, `ALPHA_SLOW=1.15`) reaches `0.38–0.42` by `P3` and moves only `+0.022` by `P4` (`cos(h_P3, h_P4) = 0.957`). `pred_ab_preP4` decodes GO at `AUC = 0.986` (`p = 0.0078`) and `sp_pfc_tgt_P4` at `AUC = 0.771` (`p = 0.0156`), yet `(P4 - P3)` subtraction collapses `err_pos` (`Δ = -0.024, p = 0.2109 ns`) and `sp_tgt_dP` (`-1.94 Hz ns`). | Continuous-time **2-stage linear cascade** (`C3`): `dz1/dt = -z1/tau1 + alpha * drv`, `dz2/dt = -z2/tau2 + beta * z1`, with `tau1 = linspace(1.2, 1.8, 12)` (tiled A/B), `tau2 = 1.2 * tau1`, `alpha = 0.85`, `beta = 0.65`, `theta = linspace(0.05, 0.85, 12)`, `sigma = 0.045`, gate `z2 > 0.04`. Exact closed-form exponential step over any `dt_s` (both per-step `dt_s = 0.002` and continuous `2.0 s` ITI with `drv = 0`). Analytically lowers `cos(h_P3, h_P4)` `0.957 -> 0.813`, lifting `GO ΔdP (pos)` `+0.047 -> +0.588` and `GO ΔdP (abs)` `+0.375 -> +1.224`. |
| **B. Missing-expectation error discarded** | Current circuit forwards only `err_pos = gate_sc * [r_v4_norm - pred_ab]_+`, ignoring `err_neg_ey_P4 = +0.2497` (`p = 0.0078, AUC = 0.987`) on the expected-but-absent token `y`. | **Dual-sign `PE+` + `PE-` channels:** `err_ab = err_pos + err_neg = gate_sc * |r_v4_norm - pred_ab|`, projecting through the same sparse extragranular `PFC` mask (`p_err = 0.125`) so sparsity is preserved. |
| **C. V1 laminar & interneuron balance** | At `P4`, `V1 S` has higher fractional LO (`+89%`) than `V1 M` (`+22%`) but fires 5x slower (`2.99` vs `14.42 Hz`). `V1 PV/SST` fire at `0.88 / 0.22 Hz` due to weak `ga_PV/ga_SST` (`0.104 / 0.079`). | V1-local laminar/interneuron balance: `ext_v1_m_gain = 0.036` (was `0.045`), `v1_ms_scale = 1.40` (on V1 `W_ee[:N_L, N_L:2*N_L]` only), `ff14_scale = 2.4` (was `3.2`, compensating `V1_S` rate), and `v1_ei_scale = 1.75` (on V1 `W_epv_all[0], W_esst_all[0]`). |

---

## 2. Exact Closed-Form 2-Stage Cascade ODE

For any `dt_s > 0` with `a1 = 1/tau1`, `a2 = 1/tau2` (`tau2 = 1.2 * tau1`, so `a1 - a2 > 0`), `z1_inf = alpha * drv * tau1`, `z2_inf = beta * tau2 * z1_inf`:

```
e1 = exp(-a1 * dt_s)
e2 = exp(-a2 * dt_s)
z1_new = clip(z1_inf + (z1 - z1_inf) * e1, 0, 1)
z2_new = clip(z2_inf + (z2 - z2_inf) * e2 + (beta / (a2 - a1)) * (z1 - z1_inf) * (expm1(-a1 * dt_s) - expm1(-a2 * dt_s)), 0, 1)
```

Note: `expm1(-a1 * dt_s) - expm1(-a2 * dt_s)` equals `e1 - e2` mathematically while avoiding catastrophic cancellation at small `dt_s`.

---

## 3. Block 5 Competing Screen Arms (`DEV_SEEDS_4 = [2018..2021]`)

Protocol: `N_HAB = 120`, `N_MAIN = 100`, `N_CTRL = 80`, `N_RRRR = 40`, counterbalanced `AAAB/AAAA` (even seeds) vs `BBBA/BBBB` (odd seeds), paired-plasticity control (`plastic_on = True`).

| Arm | Cause A (2-stage cascade `C3`) | Cause B (Dual-sign `PE+ + PE-`) | Cause C (V1 laminar/PV/SST balance) |
|---|---|---|---|
| `B5_0_Baseline` | No (1-stage `z_slow`) | No (`err_pos` only) | No (`FROZEN_W / FROZEN_R`) |
| `B5_A_DualSign_PE_Only` | No | **Yes** | No |
| `B5_B_Cascade_Only` | **Yes** | No | No |
| `B5_C_Cascade_DualSign_PE` | **Yes** | **Yes** | No |
| `B5_D_Cascade_DualSign_V1Laminar` | **Yes** | **Yes** | **Yes** |

---

## 4. Pre-Registered Selection Rule for Block 6

Pick the **minimal** arm that satisfies:
1. `PFC GO > 0` across **4/4** screen seeds;
2. Anatomical restriction `|V1 GO| / |PFC GO| < 0.15`;
3. Preserved LO (`V1, V4, PFC > 1.0 Hz`) and feature selectivity (`mean |FSI| > 0.60`);
4. `B5_D` is selected over `B5_C` **if and only if** it additionally achieves `V1 S > M` and physiological `V1 PV/SST >= 1.0 Hz` without degrading `P1/P2/P4/P5` or causing rate runaway (`> 35 Hz`). Otherwise select `B5_C` if it satisfies (1)–(3).

No ad-hoc retuning after seeing screen results.

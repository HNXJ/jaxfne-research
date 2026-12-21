# SPEC: Fixation-GLO Block 8 — Replication Qualification & Parsimonious Architecture Selection

- **Status:** SEALED PRE-EXECUTION
- **Parent Baseline:** `HNXJ/jaxfne-research@dev` (`9c6fd51fc7fc077173a96615f3291b4ab6015799`, Block 7 qualification)
- **Parent Matrix:** `docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md` (`cbf72fcb`)
- **Seeds (Screen):** `DEV_SEEDS_4 = [2018, 2019, 2020, 2021]`
- **Seeds (Qualification):** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` ONLY (`seed 2026` permanently retired; fresh confirmation seeds `[2027..2034]` owner-held and NOT executed)
- **Omission Firewall:** STRICTLY LOCKED (`zero_omissions_verified = True`; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`)
- **No Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control protocol matching `PMC11741236 Fig. 1b`.

---

## 1. Physiological Critique of Block 7 (`9c6fd51f`)

Block 7 established the 2×2 `(STD × Context)` double dissociation at matched physiological operating points (`x_std = 0.7516, x_ms = 0.4352`), and surfaced a critical physiological trade-off:
- **`B5_D` (`6 R, 3 P, 1 I, 0 F`):** Unnormalized dual-sign PE tripled `err_pfc_tgt` (`0.034 → 0.142`), pushing the ~6 targeted `PFC` neurons to excessive bursts (`PFC_tgt ΔP4 = +51.95 Hz`), driving significant inhibitory `PFC PV/SST` GO (`+1.44 / +0.55 Hz`, contradicting `PMC11741236 Fig. 4d`), and nudging `V1` noise prevalence to `2.43%` (which triggered `P6=R` & `P7=R` artificially).
- **`B5_C`:** Kept `V1 = 0.00%` and achieved `PFC GO = +1.94 Hz (p = 0.0078)`, `PFC exc% = +11.65% (p = 0.0078)`, yet still had `PFC_tgt ΔP4 = +35.42 Hz`, `PFC_SST_GO_sig = True`, and `V1 S − M = −0.63 Hz`.
- **`B5_B`:** Remained fully physiological (`PFC_tgt ΔP4 = +14.59 Hz`, `PFC PV/SST GO ns`, `V1 = 0.00%`) but had `V1 S − M = −0.63 Hz`, low `V1 PV/SST` (`0.98 / 0.23 Hz`), and modest `PFC GO` (`+0.73 Hz, p = 0.0469`).

---

## 2. Two Gain-Matched, Biophysically Motivated Refinements (`DEV_SEEDS_4` Screen)

| Arm | `err_pfc_gain` | `use_dual_sign_pe` | `ext_v1_m_gain` | `v1_ms_scale` | `ff14_scale` | `v1_ei_scale` | Rationale |
|---|---|---|---|---|---|---|---|
| `B8_A_GainMatched_DualSign` | **`0.70`** (`0.5 × (PE+ + PE-)`) | `True` | `0.045` | `1.00` | `3.2` | `1.00` | Exact mean-current parity with `B5_B` (no parameter inflation) |
| `B8_B_GainMatched_DualSign_V1Sup` | **`0.70`** (`0.5 × (PE+ + PE-)`) | `True` | `0.032` | `1.55` | `2.4` | `1.85` | `B8_A` + calibrated `V1` superficial/PV/SST balance |

---

## 3. Pre-Registered Parsimonious Selection Rule (NOT Scorecard Maximization)

1. **Mandatory Physiological Admissibility Gate:**
   - `V1, V4, PFC` mean `P4` E rates in `[2.0, 20.0] Hz`;
   - `PFC_tgt ΔP4 < 30.0 Hz` (eliminates excessive sparse-neuron bursting);
   - `|V1 GO| / |PFC GO| < 0.15` and `V1` GO unit prevalence `<= 2.0%` (no `V1` GO leakage);
   - `FSI_V4 > 0.70`;
   - Genuine `P4` GO generation (`ΔP4 > ΔP3` and `ΔP4 > 0`).
2. **Parsimony Selection Order (`DEV_SEEDS_4`):**
   - Select **`B8_B_GainMatched_DualSign_V1Sup`** iff it passes admissibility, yields `PFC GO > 0` on 4/4 seeds, achieves `V1 S − M > +0.3 Hz` and `V1 PV/SST >= 1.0 Hz`, keeps `PFC PV/SST GO` ratio `< 0.50`, and keeps `V1/V4/PFC LO > 1.0 Hz`.
   - Else select **`B8_A_GainMatched_DualSign`** iff it passes admissibility, yields `PFC GO > 0` on 4/4 seeds, improves `PFC GO` magnitude & excess prevalence over `B5_B`, and keeps `PFC_tgt ΔP4 < 30.0 Hz`.
   - Else retain minimal **`B5_B_Cascade_Only`** (already qualified in Blocks 6–7).

No ad-hoc retuning after seeing screen results.

# Fixation-OGLO — 5-Area Stage 5 Synthesis: Calibrated Schmitt-IOI & Headroom Repair (v1)

**Status:** **QUALIFIED WITH MINOR EDITS** (independent audit `cb6365bf`; `4/4` arms admissible, `4/4` `m=4` exact sign-flip Holm `< 0.05`, **`3/4` pre-registered repair targets PASS, `1/4` FAIL verbatim: `a2_p4_pfc_e_lt_19_0_hz = False`**) · `OGLO5_CONF_SEEDS_8 = [4027..4034]` remains **LOCKED**.  
**Date:** 2026-12-23  
**Sealed Spec:** [`docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE5_V1.md`](SPEC_FIXATION_OGLO_5AREA_STAGE5_V1.md) (`OPT_B_ONTH080_REFR055_FF2P35`, `ocma-automata` vote `88.8/100`)  
**Diagnostic Receipt:** [`results/fixation_oglo/fixation_oglo_5area_stage4_ioi_diag_v1.json`](../../results/fixation_oglo/fixation_oglo_5area_stage4_ioi_diag_v1.json) (`303.8 s`)  
**Stage 5 Receipt:** [`results/fixation_oglo/fixation_oglo_5area_stage5_v1.json`](../../results/fixation_oglo/fixation_oglo_5area_stage5_v1.json) (`637 s`, baseline `40b8d7a7`, `OGLO5_DEV_SEEDS_8 = [4018..4025]`)  
**Lean 4 Formal Proofs:** [`formal/fixation_glo_lean/FixationGloLean/OgloTheorems.lean`](../../formal/fixation_glo_lean/FixationGloLean/OgloTheorems.lean) (`OGLO-1..4`, 11 new theorems; 33/33 total `[propext, Classical.choice, Quot.sound]`, 0 `sorry`)  
**Empirical Firewall:** `empirical_omission_data_accessed = false` · `seed_2026_executed = false` · `use_is_stim_flag = false` · `v4_direct_bypass = 0.0` · `k_v = 0.0`.

---

## 1. Stage 4 Diagnostic Basis (Zero-Guessing Root Cause)

Read-only instrumented replay of Stage 4 (`fixation_oglo_5area_stage4_ioi_diag_v1.json`) identified the exact cause of both deficiencies:
- **`T_hat` downward bias (`-9.46% / -15.39% / -17.77%`):** Bimodal short-IOI contamination (`21.93% / 33.57% / 41.92%` `< 0.85 * SOA`) matching Lean Theorem `OGLO-4` (`ema_ioi_stationary_downward_bias`), driven by (a) intra-stimulus double-triggers (`p1` edges `990 / 1068 / 1110` vs `960` seed-trials while `refr_s = 0.35 s < slot_dur`) and (b) delay-slot noise crossings (`d1..d4` `ev0_max_mean = 0.13–0.244 > ON_TH = 0.16`). The clean mode was already accurate to `±6 ms` (`p50 = 0.998 / 1.196 / 1.494 s`).
- **`A2` (`SOA = 1000 ms`) headroom risk (`p4 PFC E = 19.81 Hz`, max seed `23.09 Hz`):** `ff_pfc_mean = 0.07127` accounted for **`90.61%`** of excitatory drive entering PFC (`err_pos = 5.11%`, `err_neg = 2.88%`, `nmda = 1.40%`).

---

## 2. Stage 4 → Stage 5 Comparison (`ON_TH: 0.16 → 0.80`, `refr_eff = max(0.35, 0.55 * t_hat)`, `FEF → PFC: 2.50 → 2.35`)

*All 4 arms (including `A1_Fixed1Hz`) share `FEF → PFC = 2.35`, keeping `A3 − A1` strictly unconfounded.*

| Arm | True SOA (s) | Stage 4 `T_hat` → `sel` | **Stage 5 `T_hat` (rel. bias) → `sel`** | **`short` IOI** | `gate` fx / D / O | `PFC O_fx / O_del / O_id` (Hz) | `FEF O_del / O_id` (Hz) | `p4 PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A5_S5_A1_Fixed1Hz_SOA1200` | `1.20` | `1.000` → `-0.2961` | **`1.0000` (`-16.667%`) → `-0.2962`** | `19.384%` | `0.0004 / 0.4694 / 0.1733` | `+0.473 / -0.941 / +0.164` | `-0.410 / +0.063` | `16.135` |
| `A5_S5_A2_CalSchmitt_SOA1000` | `1.00` | `0.905` → `+0.4919` | **`0.9991` (`-0.090%`) → `+0.7409`** | **`0.042%`** | `0.0000 / 0.0139 / 0.7548` | **`+3.36 / +3.12 / +0.92`** | **`+1.38 / +0.37`** | **`19.119`** |
| `A5_S5_A3_CalSchmitt_SOA1200` | `1.20` | `1.015` → `+0.3683` | **`1.1992` (`-0.067%`) → `+0.7691`** | **`0.083%`** | `0.0011 / 0.0005 / 0.7696` | **`+1.89 / +1.83 / +0.50`** | **`+0.79 / +0.23`** | `16.713` |
| `A5_S5_A4_CalSchmitt_SOA1500` | `1.50` | `1.233` → `+0.1217` | **`1.4993` (`-0.047%`) → `+0.3379`** | **`0.083%`** | `0.0012 / 0.0001 / 0.3380` | `+0.33 / +0.29 / +0.07` | `+0.10 / +0.03` | `13.761` |

### Pre-Registered Repair Targets (Verbatim)
- `all_arms_admissible`: **`true`** (`4/4` finite, mean `E ∈ [2, 20] Hz`, `PFC_tgt_dP4_intact < 30 Hz`)
- `all_adaptive_abs_rel_bias_lt_0p03`: **`true`** (`-0.090% / -0.067% / -0.047%`)
- `all_adaptive_short_ioi_lt_0p05`: **`true`** (`0.042% / 0.083% / 0.083%`)
- `a2_p4_pfc_e_lt_19_0_hz`: **`false`** (`19.119 Hz`, `+0.119 Hz` over target; headroom improved `4.6×` from `0.19` → `0.881 Hz` below `20.0 Hz`)

---

## 3. Primary Paired Contrasts (`m = 4`, Exact Holm Floor `4/128 = 0.03125 < 0.05`)

| Contrast (`A3_CalSchmitt − A1_Fixed1Hz` @ `1200 ms`) | Mean | 95% CI | `n_pos` | Raw `p_sf` | `p_Holm` | `paired_t_p` |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `a3_minus_a1_selectivity` | **`+1.0653`** | `[+1.0349, +1.0956]` | `8/8` | `0.00781` | **`0.03125`** | `9.80e-12` |
| `a3_minus_a1_O_temp_delay_PFC` | **`+2.7730 Hz`** | `[+1.4509, +4.0952]` | `8/8` | `0.00781` | **`0.03125`** | `0.00164` |
| `a3_minus_a1_O_ident_pooled_PFC` | `+0.3315 Hz` | **`[-0.00001, +0.6631]`** | `7/8` | `0.03906` | **`0.03906`** | **`0.05001`** |
| `a3_minus_a1_O_temp_delay_FEF` | **`+1.1962 Hz`** | `[+0.4690, +1.9234]` | `8/8` | `0.00781` | **`0.03125`** | `0.00598` |

---

## 4. Independent Critic Disclosures (`cb6365bf`, `QUALIFIED_WITH_MINOR_EDITS`)

1. **Failed headroom target (`a2_p4_pfc_e_lt_19_0_hz = false`):** `A2` dropped from `19.81 → 19.119 Hz` (`0.881 Hz` below `20.0 Hz`). Given Stage 4's per-seed `SD = 2.36 Hz` (`max = 23.09 Hz`), an `n = 8` confirmation batch still carries admissibility risk if cross-seed `mean` drifts upward. Prospective confirmation spec must report **per-seed max `p4 PFC E`** alongside cross-seed mean.
2. **Borderline parametric `O_ident_pooled_PFC` (`A3 − A1`):** Clears exact sign-flip Holm (`7/8, p_Holm = 0.03906`), while parametric `paired_t_p = 0.05001` and 95% CI barely crosses zero (`-1.26e-5 Hz`).
3. **Strong position asymmetry inside `O_ident_by_pos_PFC`:**
   - `A2` (`1000 ms`): `p2 = +2.005 Hz`, **`p3 = -0.551 Hz`**, `p4 = +1.298 Hz`
   - `A3` (`1200 ms`): `p2 = +1.553 Hz`, **`p3 = -0.429 Hz`**, `p4 = +0.364 Hz`
   - `A4` (`1500 ms`): `p2 = +0.369 Hz`, **`p3 = -0.102 Hz`**, **`p4 = -0.049 Hz`**
   The pooled identity contrast masks the adaptation-driven negative `p3` effect; prospective confirmation must report `O_ident_by_pos` alongside the pooled endpoint.
4. **Slow-tempo (`A4`, `1500 ms`) attenuation:** `gate_omit` drops from `0.7696` (`A3`) to `0.3380` (`A4`), `O_temp_delay_PFC = +0.287 Hz`, and `O_ident_pooled_PFC = +0.073 Hz` (`p4 = -0.049 Hz`).
5. **Phenomenological clock label:** `ON_TH = 0.80` and `refr_eff = max(0.35, 0.55 * t_hat)` are strictly causal (`ev0` and prior `t_hat` only), but remain **phenomenological** macroscopic operators rather than emergent spiking rhythms.

# Fixation-OGLO — 5-Area Stage 2 Synthesis: Adaptive-IOI Quadrature Oscillator (v1)

**Status:** **BOUNDED POSITIVE + DIAGNOSTIC REPAIR IDENTIFIED** · `OGLO5_CONF_SEEDS_8 = [4027..4034]` remains **LOCKED**.
**Date:** 2026-12-22
**Sealed Spec SHA:** `272faf49` (`docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE2_ADAP_IOI_V1.md`)
**Receipt:** `results/fixation_oglo/fixation_oglo_5area_stage2_v1.json` (`482.2 s`, `OGLO5_DEV_SEEDS_8 = [4018..4025]`)
**Empirical Firewall:** `empirical_omission_data_accessed = false`.

---

## 1. Key Findings (`4/4` Arms `admissibility.all_pass = true`)

| Arm | True SOA (s) | Final `T_hat` (s, SD) | `p4 PFC E` (Hz) | `gate` fx / D / O / sel | `PFC` `O_fx / O_del / O_id` (Hz) | `FEF` `O_del / O_id` (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| `A5_S2_A1_Fixed1Hz_SOA1200` | 1.20 | 1.000 (0.000) | 16.76 | 0.000 / 0.469 / 0.173 / **-0.296** | +0.48 / **-0.98** / +0.12 | -0.41 / +0.05 |
| `A5_S2_A2_AdapIOI_Sin_SOA1000` | 1.00 | **0.756** (0.032) | 19.66 | 0.025 / 0.192 / 0.277 / +0.085 | +0.98 / -0.07 / +0.29 | -0.02 / +0.10 |
| `A5_S2_A3_AdapIOI_Sin_SOA1200` | 1.20 | **0.818** (0.043) | 16.94 | 0.031 / 0.242 / 0.233 / -0.008 | +0.36 / -0.48 / +0.11 | -0.20 / +0.05 |
| `A5_S2_A4_AdapIOI_Sin_SOA1500` | 1.50 | **0.890** (0.056) | 14.01 | 0.042 / 0.260 / 0.131 / -0.128 | -0.09 / -0.28 / +0.05 | -0.12 / +0.03 |

1. **Analytical failure of fixed `1.00 Hz` clock confirmed in full spiking network:** At `1200 ms` SOA (`A1`), selectivity collapsed to **`-0.296`** (`PFC O_del = -0.98 Hz`, `FEF O_del = -0.41 Hz`), matching our analytical prediction (`-0.383`).
2. **Primary contrasts (`m = 4`, exact Holm floor `4/128 = 0.03125 < 0.05`) — `3/4` cleared:**
   - `a3_minus_a1_selectivity`: **`+0.2875`** (95% CI `[+0.2236, +0.3513]`, `8/8`, `p_Holm = 0.03125`)
   - `a3_minus_a1_O_temp_delay_PFC`: **`+0.5026 Hz`** (95% CI `[+0.3698, +0.6354]`, `8/8`, `p_Holm = 0.03125`)
   - `a3_minus_a1_O_temp_delay_FEF`: **`+0.2139 Hz`** (95% CI `[+0.1229, +0.3049]`, `8/8`, `p_Holm = 0.03125`)
   - `a3_minus_a1_O_ident_pooled_PFC`: `-0.0083 Hz` (95% CI `[-0.1422, +0.1257]`, `4/8`, `p_Holm = 0.87500`) — null.
3. **Diagnostic root cause of under-shooting `T_hat` (clear next-stage repair):**
   - Starting from `T_init = 0.70 s`, `T_hat` rose in the right order (`0.756 < 0.818 < 0.890 s`) but severely undershot the true SOAs (`1.00 / 1.20 / 1.50 s`).
   - Cause: single-threshold rising-edge detection (`ev_sum > 0.08`, `refr_s = 0.20 s`) triggers on transient spiking bursts during blank delays, injecting spurious short IOIs into the EMA and biasing `T_hat` downward.
   - **Next repair (Stage 3):** Add a causal **sustained-gate / Schmitt-trigger debounce** (e.g., `ev_sum > 0.16` sustained `>= 40 ms` with lower hysteresis release `0.04`) so `T_hat` locks cleanly onto `1.00 / 1.20 / 1.50 s`.

# Fixation-OGLO — 5-Area Stage 3: Causal Schmitt-Trigger Debounced Adaptive-IOI Oscillator (v1)

**Status:** `SEALED_PRE_EXECUTION` (`OGLO5_DEV_SEEDS_8 = [4018..4025]` ONLY; `OGLO5_CONF_SEEDS_8 = [4027..4034]` locked).
**Date:** 2026-12-22
**Baseline:** `dev@2ace60ea` (Stage 2 sealed at `results/fixation_oglo/fixation_oglo_5area_stage2_v1.json`; `OPEN-89`).
**Runner:** `scripts/run_fixation_oglo_5area_stage3.py` -> `results/fixation_oglo/fixation_oglo_5area_stage3_v1.json`.

---

## 1. Exact Targeted Repair of Stage 2 Defect (`OPEN-89`)

In Stage 2 (`272faf49`), un-debounced single-threshold edge detection (`ev_sum > 0.08`, `refr_s = 0.20 s`) flickered on delay spiking bursts, biasing `T_hat` downward (`0.756 / 0.818 / 0.890 s` vs true `1.00 / 1.20 / 1.50 s`).

**Stage 3 adds ONE causal biophysical debounce mechanism (Schmitt trigger + sustained onset):**
- Upper threshold `ON_TH = 0.16`, lower hysteresis release `OFF_TH = 0.04` on `ev_sum[:, 0]`.
- Sustained-on timer `on_dur >= 0.040 s` required before firing one rising edge per stimulus; resets when `ev_sum[:, 0] < OFF_TH`.
- Refractory window `REFR_S = 0.35 s`; valid IOI band `[0.35, 1.80] s`; EMA rate `eta_T = 0.35`; mismatched prior `T_init = 0.70 s`.
- Debounce lag compensation: phase reset sets `phi_0 = omega_n * 0.040` (`ox = A*cos(phi_0), oy = A*sin(phi_0)`), aligning phase with true onset.
- Notice `0.040 s` lag compensation + `elapsed` reset are strictly causal (no future lookahead, `use_is_stim_flag = false`).

---

## 2. Four Pre-Registered Arms & `m = 4` Primary Family (`<= 6` Holm Cap)

| Arm | Clock / Gate | `T_init` (s) | `stim/delay` (ms) | SOA (ms) | Role |
|---|---|---:|---:|---:|---|
| `A5_S3_A1_Fixed1Hz_SOA1200` | Fixed `1.00 Hz`, `cos` | 1.00 | 600 / 600 | 1200 | Hard-coded clock control |
| `A5_S3_A2_SchmittIOI_Sin_SOA1000` | Schmitt IOI, `sin` (`oy/amp`) | **0.70** | 500 / 500 | 1000 | Standard-tempo convergence check |
| `A5_S3_A3_SchmittIOI_Sin_SOA1200` | Schmitt IOI, `sin` (`oy/amp`) | **0.70** | 600 / 600 | 1200 | Direct head-to-head vs `A1` |
| `A5_S3_A4_SchmittIOI_Sin_SOA1500` | Schmitt IOI, `sin` (`oy/amp`) | **0.70** | 750 / 750 | 1500 | Slow-tempo generalization |

**Primary contrasts (`m = 4`, exact Holm floor `4/128 = 0.03125 < 0.05` at `n = 8`):**
1. `a3_minus_a1_selectivity`
2. `a3_minus_a1_O_temp_delay_PFC`
3. `a3_minus_a1_O_ident_pooled_PFC`
4. `a3_minus_a1_O_temp_delay_FEF`

# Fixation-OGLO — 5-Area Stage 2: Causal Adaptive-IOI Quadrature Oscillator (v1)

**Status:** `SEALED_PRE_EXECUTION` (`OGLO5_DEV_SEEDS_8 = [4018..4025]` ONLY; `OGLO5_CONF_SEEDS_8 = [4027..4034]` locked).
**Date:** 2026-12-22
**Baseline:** `dev@ab11d14b` (5-area Stage 1 `A5_S1_A1_M1_FF2p5` admissible at `19.69 Hz`; `OPEN-89`).
**Runner:** `scripts/run_fixation_oglo_5area_stage2.py` -> `results/fixation_oglo/fixation_oglo_5area_stage2_v1.json`.

---

## 1. Motivation (Directly Answering Claude Opus Critique #4)

Analytical check (`check_adaptive_ioi.py`, 0.1 s) showed why the Stage 1 fixed `1.00 Hz cos` gate survived `800 ms` SOA (`O_surr = 0.643, D = 0.000, sel = +0.643`) yet **fails catastrophically at slower tempos**:
- `1200 ms` SOA: `fixed 1.00 Hz cos` → `D = 0.643, O = 0.260, sel = -0.383`.
- `1500 ms` SOA: `fixed 1.00 Hz cos` → `D = 0.516, O = 0.259, sel = -0.257`.

Replacing the fixed `f_osc = 1.00 Hz` parameter with a **strictly causal online inter-onset-interval (IOI) period estimator** (`T_hat`, deliberately initialized wrong at `T_init = 0.70 s`, updated on sensory rising edges via EMA `eta_T = 0.25` for `0.25 <= IOI <= 1.80 s`, refractory `0.20 s`) + **quadrature projection** (`oy / amp > 0.35`, centered at stimulus midpoint `phi = +pi/2`) yields **scale-free theoretical gating**: `fx = 0.000, D = 0.000, O = 0.771–0.775, sel = +0.771–0.775` across `800, 1000, 1200, and 1500 ms` SOAs.

---

## 2. Strict Blind Firewall & Zero-Shortcut Invariants

- `empirical_omission_data_accessed = false`. Zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`.
- `OGLO5_DEV_SEEDS_8 = [4018..4025]` ONLY (`OGLO5_CONF_SEEDS_8 = [4027..4034]` locked).
- `use_is_stim_flag = false`, continuous exponential ITI decay across all dynamical states (incl. `amp_env`, `r_teo_ab`, `prev_ev`, `elapsed`), `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`.
- Frozen substrate from Stage 1 `A5_S1_A1_M1_FF2p5` (`FF_SCALES_5 = (3.2, 2.8, 2.8, 2.5)`, `INH_SCALES_5 = (1.0, 1.0, 1.0, 1.15, 1.30)`).

---

## 3. Four Pre-Registered Arms & `m = 4` Primary Family (`<= 6` Holm Cap)

| Arm | Clock / Gate | `T_init` (s) | `stim/delay` (ms) | SOA (ms) | Role |
|---|---|---:|---:|---:|---|
| `A5_S2_A1_Fixed1Hz_SOA1200` | Fixed `1.00 Hz`, `cos` | 1.00 | 600 / 600 | 1200 | Expected failure of hard-coded clock |
| `A5_S2_A2_AdapIOI_Sin_SOA1000` | Adaptive IOI, `sin` (`oy/amp`) | **0.70** | 500 / 500 | 1000 | Standard-tempo check (wrong prior) |
| `A5_S2_A3_AdapIOI_Sin_SOA1200` | Adaptive IOI, `sin` (`oy/amp`) | **0.70** | 600 / 600 | 1200 | Direct head-to-head vs `A1` |
| `A5_S2_A4_AdapIOI_Sin_SOA1500` | Adaptive IOI, `sin` (`oy/amp`) | **0.70** | 750 / 750 | 1500 | Slow-tempo generalization test |

**Pre-registered primary contrasts (`m = 4`, exact Holm floor `4/128 = 0.03125 < 0.05` at `n = 8`):**
1. `a3_minus_a1_selectivity` (adaptive IOI vs fixed 1.00 Hz at 1200 ms SOA)
2. `a3_minus_a1_O_temp_delay_PFC`
3. `a3_minus_a1_O_ident_pooled_PFC`
4. `a3_minus_a1_O_temp_delay_FEF`

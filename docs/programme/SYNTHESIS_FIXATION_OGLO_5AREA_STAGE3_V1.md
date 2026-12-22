# Fixation-OGLO — 5-Area Stage 3 Synthesis: Schmitt-Trigger Debounced Adaptive-IOI Oscillator (v1)

**Status:** **STRONG POSITIVE (`4/4` arms admissible, `3/4` `m=4` Holm `< 0.05`, all 3 SOAs strictly positive selectivity)** · `OGLO5_CONF_SEEDS_8 = [4027..4034]` remains **LOCKED**.
**Date:** 2026-12-22
**Sealed Spec SHA:** `fedfd70a` (`docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE3_SCHMITT_IOI_V1.md`)
**Receipt:** `results/fixation_oglo/fixation_oglo_5area_stage3_v1.json` (`548.4 s`, `OGLO5_DEV_SEEDS_8 = [4018..4025]`)
**Empirical Firewall:** `empirical_omission_data_accessed = false`.

---

## 1. Stage 2 → Stage 3 Leap (Schmitt Trigger + 40 ms Sustain + Lag Compensation)

| Arm | True SOA (s) | Stage 2 `T_hat` → `sel` | **Stage 3 `T_hat` (SD) → `sel`** | `fx` gate | `PFC` `O_fx / O_del / O_id` (Hz) | `FEF` `O_del / O_id` (Hz) | `p4 PFC E` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A5_S3_A1_Fixed1Hz_SOA1200` | 1.20 | `1.000` → `-0.296` | `1.000 (0.000)` → **`-0.2961`** | 0.0004 | +0.492 / **-0.977** / +0.177 | -0.409 / +0.063 | 16.70 |
| `A5_S3_A2_SchmittIOI_Sin_SOA1000` | 1.00 | `0.756` → `+0.085` | **`0.903 (0.051)` → `+0.4794`** | **0.0000** | **+2.719 / +1.812 / +0.694** | **+0.765 / +0.267** | 19.79 |
| `A5_S3_A3_SchmittIOI_Sin_SOA1200` | 1.20 | `0.818` → `-0.008` | **`1.013 (0.067)` → `+0.3589`** | **0.0007** | **+1.355 / +0.670 / +0.366** | **+0.263 / +0.152** | 17.14 |
| `A5_S3_A4_SchmittIOI_Sin_SOA1500` | 1.50 | `0.890` → `-0.128` | **`1.231 (0.100)` → `+0.1165`** | **0.0007** | +0.326 / -0.090 / +0.074 | -0.054 / +0.028 | 14.19 |

- **All `4/4` arms pass all admissibility criteria (`all_pass = true`).**
- **`fx` carryover quenched** from `0.025–0.042` (Stage 2) down to **`0.0000–0.0007`**.
- **All 3 SOAs (`1000 / 1200 / 1500 ms`) achieve strictly positive selectivity** from a single deliberately mismatched prior (`T_init = 0.70 s`, zero hard-coded `f_osc`).

---

## 2. Primary Paired Contrasts (`m = 4`, Exact Holm Floor `4/128 = 0.03125 < 0.05`)

| Contrast (`A3_SchmittIOI − A1_Fixed1Hz` @ `1200 ms` SOA) | Mean | 95% CI | `n_pos` | Raw `p_sf` | `p_Holm` |
|---|---:|---|---:|---:|---:|
| `a3_minus_a1_selectivity` | **+0.6550** | [+0.5191, +0.7909] | 8/8 | 0.00781 | **0.03125** |
| `a3_minus_a1_O_temp_delay_PFC` | **+1.6467** | [+0.8131, +2.4804] | 8/8 | 0.00781 | **0.03125** |
| `a3_minus_a1_O_ident_pooled_PFC` | +0.1893 | [-0.0824, +0.4610] | 4/8 | 0.22656 | 0.22656 |
| `a3_minus_a1_O_temp_delay_FEF` | **+0.6721** | [+0.2209, +1.1233] | 8/8 | 0.00781 | **0.03125** |

---

## 3. Residual Bias & Next Decision

- A modest **`~10–18%` downward residual bias** remains in `T_hat` (`0.903 / 1.013 / 1.231 s` vs `1.00 / 1.20 / 1.50 s`; `-9.7% / -15.6% / -17.9%`), which weakens `1500 ms` (`A4`: `sel = +0.1165, PFC O_del = -0.090 Hz`). **Identified mechanism (`oglo_5area_stage3.py:288–291`):** `on_dur` freezes rather than resetting inside the hysteresis band `[0.04, 0.16]`, letting separated spikes accumulate toward `0.040 s` and trigger premature false edges (accepted in `[0.35, SOA)` while omissions `>= 2.0 s` are rejected by `ioi_max = 1.80 s`), scaling bias monotonically with SOA.
- **Headroom & null note:** `A2` (`SOA = 1000 ms`) `p4 PFC E = 19.79 Hz` sits only `0.21 Hz` below the `20.0 Hz` admissibility ceiling (risk on fresh `OGLO5_CONF_SEEDS_8`); `a3_minus_a1_O_ident_pooled_PFC` is null (`+0.1893 Hz`, `4/8`, `p_Holm = 0.22656`).
- **Ready for owner decision:** `A5_S3_SchmittIOI` eliminates the hard-coded `f_osc = 1.00 Hz` clock objection (Claude Opus #4) on `OGLO5_DEV_SEEDS_8`. Any prospective confirmation on **`OGLO5_CONF_SEEDS_8 = [4027..4034]`** (with `m <= 6` primary contrasts) and any empirical unblinding (`/mnt/f/nwb-omission`) require separate explicit owner authorization.

# Fixation-OGLO — 5-Area Stage 4 Synthesis: Strict-Reset Schmitt-IOI Oscillator (v1)

**Status:** **QUALIFIED DEV RESULT (`4/4` arms admissible, `3/4` `m=4` Holm `< 0.05`; `on_dur` freeze hypothesis FALSIFIED as primary bias source)** · `OGLO5_CONF_SEEDS_8 = [4027..4034]` remains **LOCKED**.  
**Date:** 2026-12-23  
**Sealed Spec:** [`docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE4_STRICT_SCHMITT_V1.md`](SPEC_FIXATION_OGLO_5AREA_STAGE4_STRICT_SCHMITT_V1.md) (`OPT_B_STRICT_SCHMITT_ONLY`)  
**Receipt:** [`results/fixation_oglo/fixation_oglo_5area_stage4_v1.json`](../../results/fixation_oglo/fixation_oglo_5area_stage4_v1.json) (`607.3 s`, baseline `260141dd`, `OGLO5_DEV_SEEDS_8 = [4018..4025]`)  
**Empirical Firewall:** `empirical_omission_data_accessed = false`. `seed_2026_executed = false`.

---

## 1. Stage 3 → Stage 4 Comparison (Single Delta: Strict `on_dur` Reset)

Only one line changed relative to Stage 3: inside the hysteresis band `[0.04, 0.16]`, `on_dur` resets to `0.0` instead of freezing (`on_dur_n = jnp.where(is_high, on_dur + dt_s, 0.0)`). All weights (`FF = 2.5`), thresholds (`ON_TH = 0.16, OFF_TH = 0.04`), sustain (`0.040 s`), refractory (`0.35 s`), `eta_T = 0.35`, and `T_init = 0.70 s` stayed frozen.

| Arm | True SOA (s) | Stage 3 `T_hat` → `sel` | **Stage 4 `T_hat` (SD) → `sel`** | `fx` gate | `PFC O_fx / O_del / O_id` (Hz) | `FEF O_del / O_id` (Hz) | `p4 PFC E` (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A5_S4_A1_Fixed1Hz_SOA1200` | 1.20 | `1.000` → `-0.2961` | **`1.000 (0.000)` → `-0.2961`** | `0.0004` | `+0.492 / -0.977 / +0.177` | `-0.409 / +0.063` | `16.70` |
| `A5_S4_A2_StrictSchmitt_SOA1000` | 1.00 | `0.903` → `+0.4794` | **`0.905 (0.050)` → `+0.4919`** | `0.0000` | **`+2.744 / +1.858 / +0.724`** | **`+0.785 / +0.278`** | **`19.81`** |
| `A5_S4_A3_StrictSchmitt_SOA1200` | 1.20 | `1.013` → `+0.3589` | **`1.015 (0.066)` → `+0.3683`** | `0.0007` | **`+1.366 / +0.696 / +0.372`** | **`+0.272 / +0.155`** | `17.14` |
| `A5_S4_A4_StrictSchmitt_SOA1500` | 1.50 | `1.231` → `+0.1165` | **`1.233 (0.099)` → `+0.1217`** | `0.0007` | `+0.329 / -0.087 / +0.078` | `-0.052 / +0.030` | `14.19` |

- **Admissibility:** `4/4` arms pass all admissibility checks (`all_pass = true`).
- **Carryover:** `fx` remains quenched (`0.0000–0.0007`).
- **Headroom risk:** `A2` (`SOA = 1000 ms`) reaches `p4 PFC E = 19.81 Hz`, only **`0.19 Hz` below the `20.0 Hz` admissibility ceiling** (flagged explicitly for prospective confirmation on fresh seeds).

---

## 2. Primary Paired Contrasts (`m = 4`, Exact Holm Floor `4/128 = 0.03125 < 0.05`)

| Contrast (`A3_StrictSchmitt − A1_Fixed1Hz` @ `1200 ms`) | Mean | 95% CI | `n_pos` | Raw `p_sf` | `p_Holm` |
| --- | ---: | --- | ---: | ---: | ---: |
| `a3_minus_a1_selectivity` | **`+0.6645`** | `[+0.5247, +0.8042]` | `8/8` | `0.00781` | **`0.03125`** |
| `a3_minus_a1_O_temp_delay_PFC` | **`+1.6729`** | `[+0.8386, +2.5072]` | `8/8` | `0.00781` | **`0.03125`** |
| `a3_minus_a1_O_ident_pooled_PFC` | `+0.1952` | `[-0.0709, +0.4614]` | `5/8` | `0.17969` | `0.17969` |
| `a3_minus_a1_O_temp_delay_FEF` | **`+0.6813`** | `[+0.2301, +1.1324]` | `8/8` | `0.00781` | **`0.03125`** |

---

## 3. Mechanistic Interpretation & Next Gate

- **`on_dur` freezing hypothesis falsified as primary bias driver:** Strict resetting shifted `T_hat` by only **`+0.002 s`** across all three SOAs (`0.903 → 0.905`, `1.013 → 1.015`, `1.231 → 1.233 s`), leaving a `9.5%–17.8%` downward bias (`-0.095 s` at `1.00 s`, `-0.185 s` at `1.20 s`, `-0.267 s` at `1.50 s`). The bias therefore originates downstream of hysteresis freezing (candidate causes: finite-trial convergence from `T_init = 0.70 s` under `eta_T = 0.35`, refractory-gated false crossings, or envelope lag compensation).
- **Null contrast preserved:** `a3_minus_a1_O_ident_pooled_PFC` remains non-significant (`+0.1952 Hz`, `5/8`, `p_Holm = 0.17969`).
- **Ready for owner decision:** An **unsigned draft** prospective 5-area confirmation specification on locked `OGLO5_CONF_SEEDS_8 = [4027..4034]` (`m = 4 <= 6`) is staged at [`docs/programme/SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md`](SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md). Neither confirmation seeds nor empirical omission data may be accessed without explicit owner authorization.

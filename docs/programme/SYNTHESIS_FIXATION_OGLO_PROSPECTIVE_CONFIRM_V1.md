# Fixation-OGLO — Prospective Blind Confirmation Synthesis (v1)

**Status:** `CONFIRMED_BLIND_SINGLE_SHOT_WITH_DISCRETE_HOLM_FLOOR_NOTE` · `OGLO_CONF_SEEDS_8 = [3027..3034]` permanently retired.
**Date:** 2026-12-21
**Sealed Spec SHA:** `de7dcba5` (`docs/programme/SPEC_FIXATION_OGLO_PROSPECTIVE_CONFIRM_V1.md`)
**Immutable Receipt:** `results/fixation_oglo/fixation_oglo_prospective_confirm_v1.json` (`668.0 s`, 7 arms, `n = 8` fresh seeds)
**Empirical Firewall:** `empirical_omission_data_accessed = false`. Zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`.

---

## 1. Executive Summary

On eight previously unseen, now permanently retired confirmation seeds (`OGLO_CONF_SEEDS_8 = [3027..3034]`), frozen 3-area `S3_C_RelEnv_DivNormH_Quad` replicated every major developmental signature from Stage 3/4 with **7/7 arms passing all admissibility criteria** (including the rate-preserving static-STD control `S4_B` at `x_std = 0.7517, x_ms = 0.4361`):

- **F1 (Temporal Omission):** **CONFIRMED** (`fx_mean_gate_neg = 0.0001`, `gate_selectivity = +0.5264`, `O_temp_vs_fx_PFC = +1.525 Hz`, `O_temp_vs_delay_PFC = +1.243 Hz`, both `p_Holm = 0.0156`).
- **F2 (Identity Omission):** **CONFIRMED** with the pre-registered `p3` adaptation-depression signature preserved verbatim (`p2 = +0.700`, `p3 = -0.547`, `p4 = +0.513`, `pooled = +0.222 Hz`; `p_Holm = 0.0313 / 0.0313 / 0.0313 / 0.0469`).
- **F3 (Local Oddball & Admissibility):** **CONFIRMED** (`LO_V1 = +1.734`, `LO_V4 = +3.899`, `LO_PFC = +6.424 Hz`, all `p_Holm = 0.0234`; `all_pass = true`).
- **F4 (Mechanistic Ablations & Grid Robustness):** All 7 pre-registered ablation contrasts reached **8/8 unanimous direction at the exact `n = 8` sign-flip floor `p_sf = 0.0078125` (`global BH q = 0.00833`)**. Under within-family Holm with `m = 7` tests, the exact discrete floor is `7 / 128 = 0.05469`, so none can mathematically clear `p_Holm < 0.05` at `n = 8` — reported verbatim without retrospective change.

---

## 2. All Seven Arms (Fresh `OGLO_CONF_SEEDS_8`, All `admissibility.all_pass = true`)

| Arm | `E(p1–p4)` V1/V4/PFC (Hz) | `gate` fx / D / O / sel | `O_fx` PFC (Hz) | `O_del` PFC (Hz) | `O_ident` p2 / p3 / p4 / pool (Hz) | `LO_V1` (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| `S4_A_Ref_S3C` (1.00 Hz) | 5.76 / 4.66 / 9.27 | 0.0001 / 0.1238 / 0.6503 / **+0.5264** | **+1.525** | **+1.243** | +0.700 / **-0.547** / +0.513 / +0.222 | **+1.734** |
| `S4_B_MatchedStaticSTD` (0.7517/0.4361) | 5.87 / 4.77 / 9.38 | 0.0006 / 0.0410 / 0.7090 / +0.6679 | +3.128 | +1.447 | +1.578 / **+0.560** / +0.503 / +0.880 | **+0.046** |
| `S4_C_Freq_0p75Hz` | 5.76 / 4.66 / 9.36 | 0.0004 / 0.0069 / 0.4286 / +0.4217 | +0.980 | +0.950 | +0.640 / -0.375 / +0.165 / +0.144 | +1.734 |
| `S4_D_Freq_1p25Hz` | 5.76 / 4.66 / 9.13 | 0.0005 / 0.5224 / 0.0993 / **-0.4231** | +0.249 | -1.011 | +0.164 / -0.123 / +0.041 / +0.027 | +1.734 |
| `S4_E_Freq_1p50Hz` | 5.76 / 4.66 / 8.96 | 0.0001 / 0.4828 / 0.2395 / **-0.2433** | +0.608 | -0.705 | +0.381 / -0.376 / +0.263 / +0.089 | +1.734 |
| `S4_F_AmpMatched_NoPhase` (`g_duty=0.3876`) | 5.76 / 4.66 / 9.15 | 0.0000 / 0.3876 / 0.3870 / **-0.0006** | +0.393 | -0.126 | +0.234 / -0.144 / +0.369 / +0.153 | +1.734 |
| `S4_G_Grid531ms` (`532/500 ms`) | 5.62 / 4.40 / 8.76 | 0.0002 / 0.2016 / 0.5378 / **+0.3362** | **+1.032** | **+0.639** | +0.563 / -0.416 / +0.277 / +0.141 | **+1.660** |

*Exact per-arm floats for `S4_E` and `S4_F` are archived verbatim in `fixation_oglo_prospective_confirm_v1.json`; `S4_B` achieves closely matched `E(p1–p4)` (`+0.110 / +0.105 / +0.116 Hz` vs `S4_A`; `p_sf = 0.03125 / 0.6875 / 0.8203`), with the V1 shift (`+0.110 Hz`, 95% CI `[+0.029, +0.191] Hz`, ~1.9% of `5.76 Hz`, 6/8 positive) statistically nonzero at `α = 0.05`.*

---

## 3. Pre-Registered Paired Contrasts & Multiplicity (`n = 8` Independent Seeds)

| Contrast | Mean | 95% CI | `n_pos` | Raw `p_sf` | Family `p_Holm` | Global `q_BH` |
|---|---:|---|---:|---:|---:|---:|
| `matched_std_O_ident_p3_PFC` (`S4_B − S4_A`) | **+1.1071** | [+0.7523, +1.4618] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `matched_std_O_ident_pooled_PFC` (`S4_B − S4_A`) | **+0.6584** | [+0.3787, +0.9381] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `matched_std_O_temp_fx_PFC` (`S4_B − S4_A`) | +1.6029 | [+1.0264, +2.1794] | 8/8 | 0.00781 | — | — |
| `matched_std_O_temp_delay_PFC` (`S4_B − S4_A`) | +0.2037 | [-0.2502, +0.6576] | 5/8 | 0.3359 | — | — |
| `matched_std_LO_V1` (`S4_B − S4_A`) | **-1.6873** | [-1.7657, -1.6088] | 0/8 | 0.00781 | — | — |
| `freq_0p75_selectivity` (`S4_A − S4_C`) | **+0.1047** | [+0.0869, +0.1225] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `freq_1p25_selectivity` (`S4_A − S4_D`) | **+0.9495** | [+0.9449, +0.9541] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `freq_1p50_selectivity` (`S4_A − S4_E`) | **+0.7697** | [+0.7456, +0.7938] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `nophase_selectivity` (`S4_A − S4_F`) | **+0.5271** | [+0.5046, +0.5495] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `nophase_O_temp_delay_PFC` (`S4_A − S4_F`) | **+1.3691** | [+0.9257, +1.8125] | 8/8 | 0.00781 | 0.05469 | 0.00833 |
| `grid531_O_ident_pooled_PFC` (`S4_G − S4_A`) | -0.0805 | [-0.1784, +0.0174] | 2/8 | 0.1094 | — | — |
| `grid531_fx_gate` (`S4_G − S4_A`) | +0.0001 | [-0.0000, +0.0002] | 2/8 | 0.5000 | — | — |

---

## 4. Scientific Interpretation & Limitations

1. **Dynamic STD Trade-off Confirmed:** At matched active operating-point rates (`E(p1–p4)` within `~0.11 Hz`), disabling dynamic STD (`S4_B`) collapses `LO_V1` (`+1.734 → +0.046 Hz`, `0/8` positive) while **reversing `p3` identity omission** (`-0.547 → +0.560 Hz`, `+1.1071 Hz`, `8/8`) and boosting pooled `O_ident_PFC` (`+0.222 → +0.880 Hz`, `+0.6584 Hz`, `8/8`). Thus, dynamic STD drives local oddballs while antagonizing adaptation-depressed global omission responses.
2. **Causal Entrainment Tuning Confirmed:** Selectivity peaks sharply at the stimulus rate (`0.75 Hz: +0.422 < 1.00 Hz: +0.526 > 1.25 Hz: -0.423 / 1.50 Hz: -0.243`), while the amplitude/duty-matched no-phase control collapses selectivity to `-0.001` (`O_temp_vs_delay_PFC = -0.13 Hz`).
3. **Phenomenological Qualification Preserved:** `(ox, oy)`, `amp_env`, and algebraic divisive normalization `h_tilde` remain phenomenological macroscopic operators (not emergent LIF spiking oscillations). `OGLO_CONF_SEEDS_8` is permanently retired; **empirical omission unblinding remains locked** pending separate explicit owner authorization.
